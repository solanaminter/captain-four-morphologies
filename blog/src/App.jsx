import React, { useMemo, useState } from 'react'
import {
  BarChart,
  Bar,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
  Legend,
  ResponsiveContainer,
  LineChart,
  Line,
} from 'recharts'
import {
  Cpu,
  Layers,
  FlaskConical,
  FileText,
  Github,
  ArrowUpRight,
  Sparkles,
  ShieldCheck,
  Terminal,
} from 'lucide-react'
import RobotArena3D from './components/RobotArena3D.jsx'
import experimentData from './data/experimentData.json'

const MORPHS = ['arm_6dof', 'gantry_4dof', 'planar_2link', 'bimanual_dual']
const MORPH_LABELS = {
  arm_6dof: '6-DoF Arm (Src)',
  gantry_4dof: '4-DoF Gantry',
  planar_2link: '2-Link Planar',
  bimanual_dual: 'Dual-Arm Rig',
}
const METHOD_META = [
  { key: 'joint_bc_rl', label: 'Joint-Space BC+RL', color: '#64748b' },
  { key: 'zeroshot_llm_cap', label: 'Zero-Shot LLM CaP', color: '#f59e0b' },
  { key: 'sft_cap', label: 'SFT CaP (Morph 1)', color: '#38bdf8' },
  { key: 'captain_priv_critic', label: 'CaPtain (Priv-Critic)', color: '#10b981' },
]
const TASK_LABELS = {
  reach_lift: 'Reach & Lift',
  push_goal: 'Push to Goal',
  stack: 'Cube Stack',
  sort_color: 'Sort by Color',
  obstacle_clear: 'Obstacle Clear',
}

const PRIMITIVE_GROUPS = [
  {
    name: 'Perception (6)',
    color: 'text-sky-300 border-sky-500/30 bg-sky-500/10',
    items: ['perceive_obj', 'list_objects', 'get_obj_pose', 'get_obj_color', 'get_obj_size', 'get_goal_pose'],
  },
  {
    name: 'Measurement (5)',
    color: 'text-violet-300 border-violet-500/30 bg-violet-500/10',
    items: ['measure_dist', 'measure_xy_dist', 'measure_z_gap', 'is_within_reach', 'check_obstacle_between'],
  },
  {
    name: 'Proprioception & Physics (4)',
    color: 'text-amber-300 border-amber-500/30 bg-amber-500/10',
    items: ['get_ee_pose', 'get_gripper_state', 'check_contact', 'get_contact_force'],
  },
  {
    name: 'Motion & IK (5)',
    color: 'text-emerald-300 border-emerald-500/30 bg-emerald-500/10',
    items: ['move_ee', 'move_ee_relative', 'move_above', 'descend_to', 'retreat_home'],
  },
  {
    name: 'Actuation (2)',
    color: 'text-rose-300 border-rose-500/30 bg-rose-500/10',
    items: ['set_gripper', 'wait_settle'],
  },
]

function pct(v) {
  return `${(v * 100).toFixed(1)}%`
}

function heatBg(val) {
  if (val >= 0.85) return 'bg-emerald-500/25 text-emerald-200 border-emerald-500/40'
  if (val >= 0.65) return 'bg-teal-500/20 text-teal-200 border-teal-500/30'
  if (val >= 0.35) return 'bg-amber-500/20 text-amber-200 border-amber-500/30'
  return 'bg-slate-800/70 text-slate-400 border-slate-700/60'
}

export default function App() {
  const { summary, stats, trajectories } = experimentData
  const [sortCol, setSortCol] = useState('zeroshot_transfer_mean')

  const captain = summary.methods.captain_priv_critic
  const joint = summary.methods.joint_bc_rl
  const red12 = summary.ablations.reduced_12_primitives
  const binCrit = summary.ablations.binary_critic

  const sortedMethods = useMemo(() => {
    const rows = [
      ...METHOD_META.map((m) => ({ ...m, data: summary.methods[m.key], group: 'Primary' })),
      { key: 'binary_critic', label: 'Ablation: Binary Critic Only', color: '#eab308', data: binCrit, group: 'Ablation' },
      { key: 'reduced_12_primitives', label: 'Ablation: 12-Primitive API', color: '#ec4899', data: red12, group: 'Ablation' },
    ]
    return rows.sort((a, b) => {
      const av = sortCol === 'zeroshot_transfer_mean' ? a.data.zeroshot_transfer_mean : a.data.by_morphology[sortCol].success_mean
      const bv = sortCol === 'zeroshot_transfer_mean' ? b.data.zeroshot_transfer_mean : b.data.by_morphology[sortCol].success_mean
      return bv - av
    })
  }, [summary, sortCol, binCrit, red12])

  const perTaskChartData = useMemo(() => {
    const zsMorphs = MORPHS.slice(1)
    return summary.meta.tasks.map((t) => {
      const row = { task: TASK_LABELS[t] || t }
      for (const m of METHOD_META) {
        const vals = zsMorphs.map((morph) => summary.methods[m.key].by_morphology[morph].per_task[t].mean * 100)
        row[m.label] = Number((vals.reduce((a, b) => a + b, 0) / vals.length).toFixed(1))
      }
      return row
    })
  }, [summary])

  const kRoundsChartData = useMemo(() => {
    const pts = [{ round: 'K=0 (SFT)' }, { round: 'K=1' }, { round: 'K=2' }, { round: 'K=3 (CaPtain)' }]
    for (const morph of MORPHS) {
      pts[0][MORPH_LABELS[morph]] = summary.methods.sft_cap.by_morphology[morph].critic_mean
      pts[1][MORPH_LABELS[morph]] = summary.ablations.k_rounds['1'].by_morphology[morph].critic_mean
      pts[2][MORPH_LABELS[morph]] = summary.ablations.k_rounds['2'].by_morphology[morph].critic_mean
      pts[3][MORPH_LABELS[morph]] = summary.ablations.k_rounds['3'].by_morphology[morph].critic_mean
    }
    return pts
  }, [summary])

  return (
    <div className="min-h-screen bg-[#090d16] text-slate-100">
      {/* Top Nav */}
      <header className="sticky top-0 z-40 backdrop-blur-md bg-[#090d16]/85 border-b border-slate-800/80">
        <div className="max-w-6xl mx-auto px-4 sm:px-6 h-14 flex items-center justify-between">
          <div className="flex items-center gap-2.5">
            <div className="w-7 h-7 rounded-lg bg-gradient-to-br from-emerald-400 to-sky-500 flex items-center justify-center text-slate-950 font-black text-xs">
              C4
            </div>
            <span className="font-bold text-sm tracking-tight text-slate-100">
              CaPtain · Four Morphologies
            </span>
          </div>
          <nav className="hidden md:flex items-center gap-6 text-xs font-medium text-slate-400">
            <a href="#arena" className="hover:text-emerald-300 transition">3D Arena</a>
            <a href="#results" className="hover:text-emerald-300 transition">Transfer Matrix</a>
            <a href="#ablations" className="hover:text-emerald-300 transition">Ablations</a>
            <a href="#api" className="hover:text-emerald-300 transition">22-Primitive API</a>
            <a href="#figures" className="hover:text-emerald-300 transition">Figures & Paper</a>
          </nav>
          <a
            href="https://github.com/solanaminter/captain-four-morphologies"
            target="_blank"
            rel="noreferrer"
            className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg bg-slate-800/90 hover:bg-slate-700 border border-slate-700 text-xs font-medium text-slate-200 transition"
          >
            <Github className="w-3.5 h-3.5" />
            Repo
            <ArrowUpRight className="w-3 h-3" />
          </a>
        </div>
      </header>

      <main className="max-w-6xl mx-auto px-4 sm:px-6 py-10 space-y-16">
        {/* Hero Header */}
        <section className="space-y-6">
          <div className="inline-flex items-center gap-2 px-3 py-1 rounded-full bg-emerald-500/10 border border-emerald-500/30 text-emerald-300 text-xs font-medium">
            <Sparkles className="w-3.5 h-3.5" />
            Real MuJoCo Physics · Qwen2.5-Coder-3B-Instruct · {summary.meta.total_episodes_per_morphology_per_method} Episodes / Morphology / Method
          </div>

          <h1 className="text-3xl sm:text-5xl font-extrabold tracking-tight leading-[1.1] bg-gradient-to-r from-white via-slate-100 to-emerald-300 bg-clip-text text-transparent">
            Zero-Shot Morphology Transfer via Privileged-Physics Code-as-Policy
          </h1>

          <p className="max-w-3xl text-base sm:text-lg text-slate-300 leading-relaxed">
            One unified <strong className="text-white">22-primitive Python API</strong> across{' '}
            <strong className="text-emerald-300">4 radically different MuJoCo robots</strong>. Code-as-Policy programs
            fine-tuned and critic-refined only on a 6-DoF arm run unchanged on a Cartesian gantry, a 2-link planar arm,
            and a dual-arm rig with {(captain.transfer_retention_ratio * 100).toFixed(0)}% retention ({pct(captain.source_success)} on
            every robot). A joint-space BC+RL policy that solves {pct(joint.source_success)} of source episodes drops to{' '}
            {pct(joint.zeroshot_transfer_mean)} on the new bodies.
          </p>

          {/* Headline KPI Cards */}
          <div className="grid grid-cols-2 lg:grid-cols-4 gap-3 pt-2">
            <div className="p-4 rounded-2xl bg-slate-900/70 border border-emerald-500/30">
              <div className="text-xs text-slate-400">CaPtain Zero-Shot (M2–4)</div>
              <div className="text-3xl font-mono font-extrabold text-emerald-400 mt-1">
                {pct(captain.zeroshot_transfer_mean)}
              </div>
              <div className="text-[11px] text-slate-400 mt-1">
                Source (6-DoF Arm): {pct(captain.source_success)}
              </div>
            </div>

            <div className="p-4 rounded-2xl bg-slate-900/70 border border-sky-500/30">
              <div className="text-xs text-slate-400">Transfer Retention Ratio</div>
              <div className="text-3xl font-mono font-extrabold text-sky-400 mt-1">
                {(captain.transfer_retention_ratio * 100).toFixed(1)}%
              </div>
              <div className="text-[11px] text-slate-400 mt-1">
                Zero-shot / Source performance
              </div>
            </div>

            <div className="p-4 rounded-2xl bg-slate-900/70 border border-rose-500/30">
              <div className="text-xs text-slate-400">Joint-Space BC+RL (M2–4)</div>
              <div className="text-3xl font-mono font-extrabold text-rose-400 mt-1">
                {pct(joint.zeroshot_transfer_mean)}
              </div>
              <div className="text-[11px] text-slate-400 mt-1">
                Source (6-DoF Arm): {pct(joint.source_success)}
              </div>
            </div>

            <div className="p-4 rounded-2xl bg-slate-900/70 border border-amber-500/30">
              <div className="text-xs text-slate-400">22-Prim vs. 12-Prim Gain</div>
              <div className="text-3xl font-mono font-extrabold text-amber-400 mt-1">
                +{((captain.zeroshot_transfer_mean - red12.zeroshot_transfer_mean) * 100).toFixed(1)} pp
              </div>
              <div className="text-[11px] text-slate-400 mt-1">
                12-Prim Zero-Shot: {pct(red12.zeroshot_transfer_mean)}
              </div>
            </div>
          </div>
        </section>

        {/* VIRAL HERO CENTERPIECE: Interactive 3D Multi-Morphology Robot Arena */}
        <section id="arena" className="space-y-4">
          <div className="flex flex-wrap items-end justify-between gap-2">
            <div>
              <h2 className="text-2xl font-bold tracking-tight flex items-center gap-2">
                <Cpu className="w-5 h-5 text-emerald-400" />
                Interactive 3D Multi-Morphology MuJoCo Arena
              </h2>
              <p className="text-sm text-slate-400 mt-1">
                Click any robot morphology below to hot-swap bodies live while replaying real simulated MuJoCo
                trajectories executing the exact same frozen 22-primitive CaPtain program.
              </p>
            </div>
          </div>

          <RobotArena3D trajectories={trajectories} />
        </section>

        {/* Zero-Shot Transfer Matrix Table + Per-Task Chart */}
        <section id="results" className="space-y-6">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div>
              <h2 className="text-2xl font-bold tracking-tight flex items-center gap-2">
                <Layers className="w-5 h-5 text-sky-400" />
                Zero-Shot Morphology Transfer Matrix
              </h2>
              <p className="text-sm text-slate-400 mt-1">
                Mean ± SD across {summary.meta.seeds.length} seeds ({summary.meta.episodes_per_morphology_per_seed} episodes
                per morphology per seed = {summary.meta.total_episodes_per_morphology_per_method} episodes/morphology).
                Click any column header to sort.
              </p>
            </div>
          </div>

          <div className="overflow-x-auto rounded-2xl border border-slate-800 bg-[#0c1220]">
            <table className="w-full text-left border-collapse text-sm">
              <thead>
                <tr className="border-b border-slate-800 text-xs uppercase tracking-wider text-slate-400 bg-slate-900/60">
                  <th className="py-3.5 px-4">Method</th>
                  {MORPHS.map((m) => (
                    <th
                      key={m}
                      onClick={() => setSortCol(m)}
                      className="py-3.5 px-3 cursor-pointer hover:text-emerald-300 transition text-center"
                    >
                      {MORPH_LABELS[m]} {sortCol === m ? '▼' : ''}
                    </th>
                  ))}
                  <th
                    onClick={() => setSortCol('zeroshot_transfer_mean')}
                    className="py-3.5 px-4 cursor-pointer hover:text-emerald-300 transition text-center text-emerald-300"
                  >
                    Zero-Shot Mean (M2–4) {sortCol === 'zeroshot_transfer_mean' ? '▼' : ''}
                  </th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-800/70">
                {sortedMethods.map((row) => (
                  <tr key={row.key} className="hover:bg-slate-800/30 transition">
                    <td className="py-3 px-4 font-medium text-slate-100 flex items-center gap-2">
                      <span className="w-2.5 h-2.5 rounded-full shrink-0" style={{ backgroundColor: row.color }} />
                      <span>{row.label}</span>
                      {row.group === 'Ablation' && (
                        <span className="text-[10px] font-mono px-1.5 py-0.5 rounded bg-slate-800 text-slate-400">
                          ABLATION
                        </span>
                      )}
                    </td>
                    {MORPHS.map((m) => {
                      const bm = row.data.by_morphology[m]
                      return (
                        <td key={m} className="py-2.5 px-2 text-center font-mono text-xs">
                          <span className={`inline-block px-2.5 py-1 rounded-lg border ${heatBg(bm.success_mean)}`}>
                            {(bm.success_mean * 100).toFixed(1)}%{' '}
                            <span className="opacity-70">±{(bm.success_std * 100).toFixed(1)}</span>
                          </span>
                        </td>
                      )
                    })}
                    <td className="py-2.5 px-4 text-center font-mono text-sm font-bold text-emerald-300">
                      {pct(row.data.zeroshot_transfer_mean)}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>

          {/* Per-Task Bar Chart */}
          <div className="p-5 rounded-2xl border border-slate-800 bg-[#0c1220]">
            <h3 className="text-base font-bold text-slate-100 mb-1">
              Per-Task Zero-Shot Success Rate (Averaged Across Unseen Morphologies 2–4)
            </h3>
            <p className="text-xs text-slate-400 mb-4">
              SFT and CaPtain programs solve 4 of 5 tasks on every unseen robot. Obstacle Clear is unsolved by every
              method, including on the source arm.
            </p>
            <div className="h-[300px] w-full">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={perTaskChartData} margin={{ top: 10, right: 16, left: 0, bottom: 5 }}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                  <XAxis dataKey="task" stroke="#94a3b8" fontSize={12} />
                  <YAxis stroke="#94a3b8" fontSize={12} domain={[0, 105]} unit="%" />
                  <Tooltip
                    contentStyle={{ backgroundColor: '#0f172a', borderColor: '#334155', borderRadius: 10, fontSize: 12 }}
                  />
                  <Legend wrapperStyle={{ fontSize: 12 }} />
                  {METHOD_META.map((m) => (
                    <Bar key={m.key} dataKey={m.label} fill={m.color} radius={[5, 5, 0, 0]} />
                  ))}
                </BarChart>
              </ResponsiveContainer>
            </div>
          </div>
        </section>

        {/* Ablations & Refinement Scaling */}
        <section id="ablations" className="grid grid-cols-1 lg:grid-cols-2 gap-6">
          <div className="p-5 rounded-2xl border border-slate-800 bg-[#0c1220]">
            <h3 className="text-base font-bold text-slate-100 mb-1 flex items-center gap-2">
              <FlaskConical className="w-4 h-4 text-amber-400" />
              Morph-1 Refinement Rounds (K) → Critic Score on Every Robot
            </h3>
            <p className="text-xs text-slate-400 mb-4">
              Refinement uses only Morph-1 privileged physics. It raises the mean critic score on all four robots and
              removes runtime errors ({(stats.execution_error_rate.sft_cap * 100).toFixed(0)}% → {(stats.execution_error_rate.captain_priv_critic * 100).toFixed(0)}%),
              but binary success stays at {pct(captain.zeroshot_transfer_mean)}: the critic did not add solved tasks over SFT.
            </p>
            <div className="h-[260px] w-full">
              <ResponsiveContainer width="100%" height="100%">
                <LineChart data={kRoundsChartData} margin={{ top: 10, right: 16, left: 0, bottom: 5 }}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                  <XAxis dataKey="round" stroke="#94a3b8" fontSize={12} />
                  <YAxis stroke="#94a3b8" fontSize={12} domain={[0.7, 0.95]} />
                  <Tooltip
                    contentStyle={{ backgroundColor: '#0f172a', borderColor: '#334155', borderRadius: 10, fontSize: 12 }}
                  />
                  <Legend wrapperStyle={{ fontSize: 11 }} />
                  <Line type="monotone" dataKey="6-DoF Arm (Src)" stroke="#38bdf8" strokeWidth={2.5} strokeDasharray="5 5" />
                  <Line type="monotone" dataKey="4-DoF Gantry" stroke="#a78bfa" strokeWidth={2.5} />
                  <Line type="monotone" dataKey="2-Link Planar" stroke="#34d399" strokeWidth={2.5} />
                  <Line type="monotone" dataKey="Dual-Arm Rig" stroke="#fb923c" strokeWidth={2.5} />
                </LineChart>
              </ResponsiveContainer>
            </div>
          </div>

          <div className="p-5 rounded-2xl border border-slate-800 bg-[#0c1220] flex flex-col justify-between">
            <div>
              <h3 className="text-base font-bold text-slate-100 mb-1 flex items-center gap-2">
                <ShieldCheck className="w-4 h-4 text-emerald-400" />
                Statistical Significance (Zero-Shot Morphs 2–4, n=450)
              </h3>
              <p className="text-xs text-slate-400 mb-4">
                Paired exact McNemar &amp; bootstrap 95% CI comparisons of CaPtain against each baseline &amp; ablation.
              </p>
              <div className="space-y-2.5">
                {Object.entries(stats.significance_tests_zeroshot_m2_m4).map(([k, v]) => (
                  <div
                    key={k}
                    className="flex items-center justify-between p-3 rounded-xl bg-slate-900/70 border border-slate-800 text-xs"
                  >
                    <span className="font-mono text-slate-200">{k.replace('captain_vs_', 'CaPtain vs. ')}</span>
                    <div className="flex items-center gap-3 font-mono">
                      <span className={v.delta_zeroshot_pp >= 0 ? 'text-emerald-400 font-bold' : 'text-rose-400'}>
                        {v.delta_zeroshot_pp >= 0 ? '+' : ''}
                        {v.delta_zeroshot_pp.toFixed(1)} pp
                      </span>
                      <span className="text-slate-400">
                        p = {v.mcnemar_p < 1e-4 ? '< 1e-4' : v.mcnemar_p.toFixed(4)}
                      </span>
                    </div>
                  </div>
                ))}
              </div>
            </div>
          </div>
        </section>

        {/* 22-Primitive API Spec */}
        <section id="api" className="space-y-4">
          <div>
            <h2 className="text-2xl font-bold tracking-tight flex items-center gap-2">
              <Terminal className="w-5 h-5 text-emerald-400" />
              The Unified 22-Primitive Control API
            </h2>
            <p className="text-sm text-slate-400 mt-1">
              All morphology-specific inverse kinematics, joint limits, and dual-arm routing live strictly below this
              22-primitive boundary. Removing the 10 perception/measurement/contact primitives causes a{' '}
              <strong className="text-amber-300">
                {((captain.zeroshot_transfer_mean - red12.zeroshot_transfer_mean) * 100).toFixed(1)} percentage-point
              </strong>{' '}
              collapse in zero-shot transfer.
            </p>
          </div>
          <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-5 gap-3">
            {PRIMITIVE_GROUPS.map((g) => (
              <div key={g.name} className="p-3.5 rounded-2xl bg-[#0c1220] border border-slate-800 space-y-2.5">
                <div className={`inline-block px-2 py-0.5 rounded-md border text-[11px] font-semibold ${g.color}`}>
                  {g.name}
                </div>
                <ul className="space-y-1.5 font-mono text-xs text-slate-300">
                  {g.items.map((fn) => (
                    <li key={fn} className="truncate">
                      api.<span className="text-white">{fn}</span>()
                    </li>
                  ))}
                </ul>
              </div>
            ))}
          </div>
        </section>

        {/* Publication Figures Gallery & Paper */}
        <section id="figures" className="space-y-6">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div>
              <h2 className="text-2xl font-bold tracking-tight flex items-center gap-2">
                <FileText className="w-5 h-5 text-sky-400" />
                Publication Figures &amp; Technical Paper
              </h2>
              <p className="text-sm text-slate-400 mt-1">
                Every figure is generated directly from executed MuJoCo + Modal GPU JSON/CSV artifacts (300 DPI PNG + SVG).
              </p>
            </div>
            <a
              href="https://github.com/solanaminter/captain-four-morphologies/blob/main/paper/main.pdf"
              target="_blank"
              rel="noreferrer"
              className="inline-flex items-center gap-2 px-4 py-2 rounded-xl bg-emerald-500 hover:bg-emerald-400 text-slate-950 font-semibold text-xs transition"
            >
              <FileText className="w-4 h-4" />
              Read LaTeX Paper (PDF)
              <ArrowUpRight className="w-3.5 h-3.5" />
            </a>
          </div>

          <div className="grid grid-cols-1 md:grid-cols-2 gap-5">
            {[
              { file: 'fig1_transfer_matrix.png', title: 'Figure 1 · Zero-Shot Transfer Matrix & 95% CIs' },
              { file: 'fig2_per_task_breakdown.png', title: 'Figure 2 · Per-Task Zero-Shot Generalization' },
              { file: 'fig3_ablations_refinement.png', title: 'Figure 3 · K-Round Refinement & Component Ablations' },
              { file: 'fig4_physics_trajectories.png', title: 'Figure 4 · Privileged-Physics Alignment & Rollout Curves' },
            ].map((fig) => (
              <div key={fig.file} className="rounded-2xl overflow-hidden border border-slate-800 bg-white">
                <img src={`./figures/${fig.file}`} alt={fig.title} className="w-full h-auto block" />
                <div className="px-4 py-2.5 bg-[#0c1220] border-t border-slate-800 text-xs font-medium text-slate-300">
                  {fig.title}
                </div>
              </div>
            ))}
          </div>

          {/* Limitations */}
          <div className="p-5 rounded-2xl border border-slate-800 bg-[#0c1220] space-y-2">
            <h3 className="text-sm font-bold text-slate-200 uppercase tracking-wider">Limitations &amp; Future Work</h3>
            <p className="text-sm text-slate-400 leading-relaxed">
              Transfer relies on hand-written, morphology-specific IK and gripper adapters beneath the 22-primitive
              layer, a shared tabletop workspace, and one active end-effector at a time. The privileged critic matched
              the binary-success critic and plain SFT on success (all {pct(captain.zeroshot_transfer_mean)}); a 3B model with 4
              candidates x 3 rounds never found an Obstacle Clear solution. Programs are deterministic per seed, so episode-level
              tests overstate independence; seed-level variance is near zero. Results are simulation-only.
            </p>
          </div>
        </section>
      </main>

      <footer className="border-t border-slate-800/80 py-8 text-center text-xs text-slate-500">
        CaPtain Four Morphologies · Executed on Modal A10G + MuJoCo · Built with React, Tailwind, Recharts &amp; Three.js
      </footer>
    </div>
  )
}
