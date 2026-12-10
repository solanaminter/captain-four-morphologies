"""Code-as-Policy LLM Methods: Zero-Shot Base LLM, Morph-1 SFT (LoRA), and Privileged-Physics Critic CaPtain.

All training, rejection sampling, LoRA SFT, and Privileged-Physics Critic refinement happen
EXCLUSIVELY on Morphology 1 (arm_6dof). Morphologies 2, 3, and 4 are NEVER seen until
zero-shot evaluation of the frozen Python programs.
"""

from __future__ import annotations

import re
from typing import Dict, List, Optional, Sequence, Tuple
import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import LoraConfig, get_peft_model

from .api_22 import (
    API_DOCSTRING,
    PRIMITIVE_LIST,
    REDUCED_12_PRIMITIVES,
    execute_policy_code,
)
from .morphologies import MORPHOLOGY_NAMES
from .tasks import TASK_DESCRIPTIONS, TASK_NAMES, sample_task


MODEL_ID = "Qwen/Qwen2.5-Coder-3B-Instruct"

REDUCED_12_DOCSTRING = """Available 12-Primitive Control API (accessible via object `api`):
  api.list_objects() -> list[str]
  api.get_obj_pose(name) -> (x, y, z)
  api.get_goal_pose(name) -> (x, y, z)
  api.get_ee_pose() -> (x, y, z)
  api.get_gripper_state() -> float (0.0=closed, 1.0=open)
  api.move_ee(x, y, z, yaw=0.0, speed=1.0) -> bool
  api.move_ee_relative(dx, dy, dz, speed=1.0) -> bool
  api.move_above(target, clearance=0.12) -> bool
  api.descend_to(z, speed=0.6) -> bool
  api.retreat_home() -> bool
  api.set_gripper(open_frac) -> bool
  api.wait_settle(steps=25) -> None
"""

TASK_ENTITIES = {
    "reach_lift": {"objects": ["red_cube", "blue_cube"], "goals": ["lift_zone"]},
    "push_goal": {"objects": ["blue_cube"], "goals": ["green_goal"]},
    "stack": {"objects": ["red_cube", "blue_cube"], "goals": ["stack_base"]},
    "sort_color": {"objects": ["red_cube", "blue_cube"], "goals": ["red_zone", "blue_zone"]},
    "obstacle_clear": {"objects": ["red_cube", "yellow_obstacle"], "goals": ["green_goal"]},
}

# Morph-1 verified SFT corpus seeds (demonstrating clean usage of the 22-primitive API on Morph 1)
MORPH1_SFT_DEMOS: Dict[str, List[str]] = {
    "reach_lift": [
        """def run_policy(api):
    info = api.perceive_obj("red_cube")
    if not info["exists"]:
        return
    p = info["pos"]
    api.set_gripper(1.0)
    api.move_above("red_cube", clearance=0.12)
    api.descend_to(p[2] + 0.002, speed=0.5)
    api.set_gripper(0.0)
    api.wait_settle(20)
    if api.check_contact("red_cube") or api.get_contact_force("red_cube") > 0.1:
        api.move_ee(p[0], p[1], 0.20, speed=0.7)
    else:
        api.move_ee(p[0], p[1], 0.20, speed=0.6)
    api.wait_settle(15)
""",
    ],
    "push_goal": [
        """def run_policy(api):
    p = api.get_obj_pose("blue_cube")
    g = api.get_goal_pose("green_goal")
    if api.measure_xy_dist(p, g) <= 0.04:
        return
    api.set_gripper(1.0)
    api.move_above("blue_cube", clearance=0.12)
    api.descend_to(p[2] + 0.002, speed=0.5)
    api.set_gripper(0.0)
    api.wait_settle(20)
    api.move_ee(p[0], p[1], 0.15, speed=0.7)
    api.move_ee(g[0], g[1], 0.15, speed=0.8)
    api.descend_to(0.032, speed=0.5)
    api.set_gripper(1.0)
    api.wait_settle(15)
    api.move_ee_relative(0.0, 0.0, 0.10)
""",
    ],
    "stack": [
        """def run_policy(api):
    r = api.get_obj_pose("red_cube")
    b = api.get_obj_pose("blue_cube")
    sz = api.get_obj_size("blue_cube")
    api.set_gripper(1.0)
    api.move_above("red_cube", clearance=0.12)
    api.descend_to(r[2] + 0.002, speed=0.5)
    api.set_gripper(0.0)
    api.wait_settle(20)
    api.move_ee(r[0], r[1], 0.16, speed=0.7)
    api.move_ee(b[0], b[1], 0.16, speed=0.7)
    api.descend_to(b[2] + sz[2] + 0.004, speed=0.45)
    api.set_gripper(1.0)
    api.wait_settle(20)
    api.move_ee_relative(0.0, 0.0, 0.12)
""",
    ],
    "sort_color": [
        """def run_policy(api):
    for obj_name in api.list_objects():
        color = api.get_obj_color(obj_name)
        zone = "red_zone" if color == "red" else "blue_zone"
        p = api.get_obj_pose(obj_name)
        g = api.get_goal_pose(zone)
        if api.measure_xy_dist(p, g) <= 0.05:
            continue
        api.set_gripper(1.0)
        api.move_above(obj_name, clearance=0.12)
        api.descend_to(p[2] + 0.002, speed=0.5)
        api.set_gripper(0.0)
        api.wait_settle(20)
        api.move_ee(p[0], p[1], 0.16, speed=0.7)
        api.move_ee(g[0], g[1], 0.16, speed=0.8)
        api.descend_to(0.032, speed=0.5)
        api.set_gripper(1.0)
        api.wait_settle(15)
        api.move_ee_relative(0.0, 0.0, 0.11)
""",
    ],
    "obstacle_clear": [
        """def run_policy(api):
    r = api.get_obj_pose("red_cube")
    g = api.get_goal_pose("green_goal")
    obs = api.check_obstacle_between(r, g, ignore=["red_cube"])
    if obs is None:
        obs = "yellow_obstacle"
    op = api.get_obj_pose(obs)
    api.set_gripper(1.0)
    api.move_above(obs, clearance=0.12)
    api.descend_to(op[2] + 0.002, speed=0.5)
    api.set_gripper(0.0)
    api.wait_settle(20)
    api.move_ee(op[0], op[1], 0.16, speed=0.7)
    api.move_ee(0.0, 0.16, 0.16, speed=0.8)
    api.descend_to(0.034, speed=0.5)
    api.set_gripper(1.0)
    api.wait_settle(15)
    api.move_ee_relative(0.0, 0.0, 0.11)

    r = api.get_obj_pose("red_cube")
    api.move_above("red_cube", clearance=0.12)
    api.descend_to(r[2] + 0.002, speed=0.5)
    api.set_gripper(0.0)
    api.wait_settle(20)
    api.move_ee(r[0], r[1], 0.16, speed=0.7)
    api.move_ee(g[0], g[1], 0.16, speed=0.8)
    api.descend_to(0.032, speed=0.5)
    api.set_gripper(1.0)
    api.wait_settle(15)
    api.move_ee_relative(0.0, 0.0, 0.11)
""",
    ],
}


def extract_python_code(text: str) -> str:
    """Extract Python code block from LLM output."""
    m = re.search(r"```(?:python)?\s*\n(.*?)```", text, flags=re.DOTALL | re.IGNORECASE)
    if m:
        return m.group(1).strip()
    # Fallback: locate `def run_policy`
    idx = text.find("def run_policy")
    if idx != -1:
        return text[idx:].strip()
    return text.strip()


def build_task_prompt(
    task_name: str,
    api_doc: str = API_DOCSTRING,
    feedback: Optional[str] = None,
    prev_code: Optional[str] = None,
) -> List[Dict[str, str]]:
    ent = TASK_ENTITIES[task_name]
    sys_msg = (
        "You are an expert robotics Code-as-Policy synthesizer. Write a concise, reliable Python "
        "function `def run_policy(api):` using ONLY the provided `api` primitives and Python `math`. "
        "Do not import external libraries. Output ONLY a single ```python ... ``` code block."
    )
    user_msg = (
        f"{api_doc}\n"
        f"Task: {task_name}\n"
        f"Instruction: {TASK_DESCRIPTIONS[task_name]}\n"
        f"Scene objects: {ent['objects']}\n"
        f"Goal zones: {ent['goals']}\n"
    )
    if prev_code and feedback:
        user_msg += (
            f"\nPrevious attempt:\n```python\n{prev_code}\n```\n"
            f"Simulator evaluation feedback:\n{feedback}\n"
            "Fix every issue above and output an improved `def run_policy(api):` inside ```python ... ```."
        )
    else:
        user_msg += "\nWrite `def run_policy(api):` inside a ```python ... ``` code block."
    return [{"role": "system", "content": sys_msg}, {"role": "user", "content": user_msg}]


class QwenCodePolicyRunner:
    """Manages Qwen2.5-Coder-3B-Instruct loading, LoRA SFT on Morph 1, and batched generation."""

    def __init__(self, model_id: str = MODEL_ID, device: str = "cuda"):
        self.model_id = model_id
        self.device = device
        self.tokenizer = AutoTokenizer.from_pretrained(model_id)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.tokenizer.padding_side = "left"
        self.base_model = AutoModelForCausalLM.from_pretrained(
            model_id,
            torch_dtype=torch.bfloat16,
            device_map="auto",
        )
        self.base_model.eval()
        self.sft_model = None

    @torch.no_grad()
    def generate_codes(
        self,
        model,
        messages: List[Dict[str, str]],
        n_samples: int = 1,
        temperature: float = 0.6,
        max_new_tokens: int = 380,
        seed: int = 0,
    ) -> List[str]:
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        prompt = self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        inputs = self.tokenizer([prompt] * n_samples, return_tensors="pt", padding=True).to(model.device)
        in_len = inputs["input_ids"].shape[1]
        out = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=(temperature > 0.0),
            temperature=max(temperature, 1e-4),
            top_p=0.92,
            pad_token_id=self.tokenizer.pad_token_id,
        )
        codes = []
        for i in range(n_samples):
            gen_text = self.tokenizer.decode(out[i][in_len:], skip_special_tokens=True)
            codes.append(extract_python_code(gen_text))
        return codes

    def train_sft_lora_morph1(self, seed: int = 0) -> None:
        """Fine-tune LoRA adapter EXCLUSIVELY on Morph-1 verified 22-primitive trajectories."""
        torch.manual_seed(seed)
        lora_cfg = LoraConfig(
            r=16,
            lora_alpha=32,
            lora_dropout=0.05,
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
            bias="none",
            task_type="CAUSAL_LM",
        )
        # Wrap fresh LoRA on base model
        self.sft_model = get_peft_model(self.base_model, lora_cfg)
        self.sft_model.train()

        # Build verified Morph-1 SFT training examples (verify every demo on Morph 1 first!)
        train_pairs: List[Tuple[str, str]] = []
        for tname in TASK_NAMES:
            spec = sample_task(tname, 7000 + seed * 100)
            for demo_code in MORPH1_SFT_DEMOS[tname]:
                ev = execute_policy_code(demo_code, "arm_6dof", spec)
                if ev["success"]:
                    msgs = build_task_prompt(tname, API_DOCSTRING)
                    prompt_str = self.tokenizer.apply_chat_template(
                        msgs, tokenize=False, add_generation_prompt=True
                    )
                    target_str = f"```python\n{demo_code.strip()}\n```{self.tokenizer.eos_token}"
                    train_pairs.append((prompt_str, target_str))

        opt = torch.optim.AdamW(self.sft_model.parameters(), lr=2.5e-4, weight_decay=0.01)
        self.tokenizer.padding_side = "right"
        for _epoch in range(6):
            for prompt_str, target_str in train_pairs:
                full_str = prompt_str + target_str
                p_ids = self.tokenizer(prompt_str, return_tensors="pt")["input_ids"]
                f_enc = self.tokenizer(full_str, return_tensors="pt", truncation=True, max_length=1024)
                input_ids = f_enc["input_ids"].to(self.sft_model.device)
                labels = input_ids.clone()
                labels[:, : p_ids.shape[1]] = -100
                out = self.sft_model(input_ids=input_ids, labels=labels)
                opt.zero_grad()
                out.loss.backward()
                torch.nn.utils.clip_grad_norm_(self.sft_model.parameters(), 1.0)
                opt.step()

        self.tokenizer.padding_side = "left"
        self.sft_model.eval()

    def unload_sft_adapter(self) -> None:
        if self.sft_model is not None:
            self.base_model = self.sft_model.unload()
            self.sft_model = None
            self.base_model.eval()


def eval_program_on_morph(
    code: str,
    morphology: str,
    task_name: str,
    eval_seeds: Sequence[int],
    allowed_primitives: Optional[Sequence[str]] = None,
) -> List[Dict]:
    out = []
    for es in eval_seeds:
        spec = sample_task(task_name, es)
        ev = execute_policy_code(code, morphology, spec, allowed_primitives=allowed_primitives)
        out.append({
            "seed": es,
            "success": ev["success"],
            "critic_score": ev["critic_score"],
            "task_score": ev["task_score"],
            "max_contact_force": ev["max_contact_force"],
            "num_primitive_calls": ev["num_primitive_calls"],
            "unique_primitives": ev["unique_primitives"],
            "error": ev["error"],
        })
    return out


def refine_on_morph1(
    runner: QwenCodePolicyRunner,
    model,
    task_name: str,
    seed: int,
    k_rounds: int = 3,
    n_candidates: int = 4,
    privileged_critic: bool = True,
    allowed_primitives: Optional[Sequence[str]] = None,
) -> Dict:
    """Iterative Best-of-N refinement STRICTLY on Morphology 1 (arm_6dof) validation scenes."""
    api_doc = API_DOCSTRING if allowed_primitives is None else REDUCED_12_DOCSTRING
    val_seeds = [9000 + seed * 100 + i for i in range(3)]

    best_code = ""
    best_score = -1.0
    best_success_rate = -1.0
    best_feedback = ""
    round_history: List[Dict] = []

    for r in range(1, k_rounds + 1):
        if r == 1:
            msgs = build_task_prompt(task_name, api_doc=api_doc)
        else:
            msgs = build_task_prompt(
                task_name,
                api_doc=api_doc,
                feedback=best_feedback,
                prev_code=best_code,
            )
        codes = runner.generate_codes(
            model,
            msgs,
            n_samples=n_candidates,
            temperature=0.65 if r == 1 else 0.50,
            seed=seed * 100 + r * 17,
        )
        for cand in codes:
            evals = []
            for vs in val_seeds:
                spec = sample_task(task_name, vs)
                ev = execute_policy_code(cand, "arm_6dof", spec, allowed_primitives=allowed_primitives)
                evals.append(ev)
            sr = float(np.mean([1.0 if e["success"] else 0.0 for e in evals]))
            mean_critic = float(np.mean([e["critic_score"] for e in evals]))
            mean_force = float(np.mean([e["max_contact_force"] for e in evals]))

            if privileged_critic:
                sel_metric = mean_critic
            else:
                # Binary critic only sees pass/fail rate
                sel_metric = sr

            if sel_metric > best_score or (abs(sel_metric - best_score) < 1e-6 and sr > best_success_rate):
                best_score = sel_metric
                best_success_rate = sr
                best_code = cand
                if privileged_critic:
                    diags = []
                    for e in evals:
                        diags.extend(e["diagnostics"])
                    uniq_diags = list(dict.fromkeys(diags))[:3]
                    best_feedback = (
                        f"Morph-1 Privileged-Physics Critic Score: {mean_critic:.3f}/1.000 "
                        f"(Success: {sr*100:.0f}%, Mean Max Contact Force: {mean_force:.1f}N).\n"
                        + ("Diagnostics:\n- " + "\n- ".join(uniq_diags) if uniq_diags else "All validation checks passed cleanly.")
                    )
                else:
                    best_feedback = (
                        f"Binary Evaluation Result: {'PASS' if sr >= 1.0 else 'FAIL'} "
                        f"({int(round(sr * len(val_seeds)))}/{len(val_seeds)} episodes succeeded)."
                    )

        round_history.append({
            "round": r,
            "best_morph1_score": round(best_score, 4),
            "best_morph1_success": round(best_success_rate, 4),
            "best_code": best_code,
        })
        if best_success_rate >= 1.0 and best_score >= 0.96:
            # Fill remaining rounds with frozen winner
            for r_rem in range(r + 1, k_rounds + 1):
                round_history.append({
                    "round": r_rem,
                    "best_morph1_score": round(best_score, 4),
                    "best_morph1_success": round(best_success_rate, 4),
                    "best_code": best_code,
                })
            break

    return {
        "best_code": best_code,
        "best_morph1_score": round(best_score, 4),
        "best_morph1_success": round(best_success_rate, 4),
        "round_history": round_history,
    }
