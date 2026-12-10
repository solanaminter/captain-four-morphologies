import React, { useEffect, useMemo, useRef, useState } from 'react'
import * as THREE from 'three'
import { OrbitControls } from 'three/examples/jsm/controls/OrbitControls.js'
import {
  Play,
  Pause,
  RotateCcw,
  SkipBack,
  SkipForward,
  Code2,
  Activity,
  CheckCircle2,
  XCircle,
  Camera,
  Cpu,
} from 'lucide-react'

const MORPH_ORDER = ['arm_6dof', 'gantry_4dof', 'planar_2link', 'bimanual_dual']

const MORPH_INFO = {
  arm_6dof: {
    label: '6-DoF Arm',
    sub: 'Source (Trained)',
    badge: 'SOURCE',
    accent: '#38bdf8',
    dof: '6 Revolute + 2 Grip',
  },
  gantry_4dof: {
    label: '4-DoF Gantry',
    sub: 'Zero-Shot Transfer',
    badge: 'ZERO-SHOT',
    accent: '#a78bfa',
    dof: '3 Prismatic + 1 Yaw',
  },
  planar_2link: {
    label: '2-Link Planar',
    sub: 'Zero-Shot Transfer',
    badge: 'ZERO-SHOT',
    accent: '#34d399',
    dof: '2 Planar Rev + Z Quill',
  },
  bimanual_dual: {
    label: 'Dual-Arm Rig',
    sub: 'Zero-Shot Transfer',
    badge: 'ZERO-SHOT',
    accent: '#fb923c',
    dof: '2× (4 Rev + 2 Grip)',
  },
}

const TASK_LABELS = {
  reach_lift: 'Reach & Lift',
  push_goal: 'Push to Goal',
  stack: 'Cube Stack',
  sort_color: 'Sort by Color',
  obstacle_clear: 'Obstacle Clear',
}

// Convert MuJoCo (x, y, z) Z-up -> Three.js (x, z, -y) Y-up
function mjToThree(p) {
  return new THREE.Vector3(p[0], p[2], -p[1])
}

function mjQuatToThree(q) {
  // MuJoCo quat is [w, x, y, z]
  return new THREE.Quaternion(q[1], q[3], -q[2], q[0])
}

function positionCylinderBetween(mesh, a, b) {
  const dir = new THREE.Vector3().subVectors(b, a)
  const len = dir.length()
  if (len < 1e-5) {
    mesh.visible = false
    return
  }
  mesh.visible = true
  mesh.position.copy(a).add(b).multiplyScalar(0.5)
  mesh.scale.set(1, len, 1)
  mesh.quaternion.setFromUnitVectors(new THREE.Vector3(0, 1, 0), dir.normalize())
}

function lerpVec3(a, b, t) {
  return new THREE.Vector3(
    a[0] + (b[0] - a[0]) * t,
    a[2] + (b[2] - a[2]) * t,
    -(a[1] + (b[1] - a[1]) * t),
  )
}

export default function RobotArena3D({ trajectories }) {
  const taskKeys = useMemo(() => Object.keys(trajectories?.tasks || {}), [trajectories])
  const [selectedTask, setSelectedTask] = useState(taskKeys.includes('stack') ? 'stack' : taskKeys[0] || 'reach_lift')
  const [selectedMorph, setSelectedMorph] = useState('arm_6dof')
  const [isPlaying, setIsPlaying] = useState(true)
  const [speed, setSpeed] = useState(1.0)
  const [progress, setProgress] = useState(0) // 0..1 normalized
  const [showCode, setShowCode] = useState(false)
  const [camPreset, setCamPreset] = useState('iso')

  const mountRef = useRef(null)
  const sceneStateRef = useRef(null)
  const playRef = useRef({ isPlaying: true, speed: 1.0, progress: 0 })

  const taskData = trajectories?.tasks?.[selectedTask]
  const morphData = taskData?.morphologies?.[selectedMorph]
  const frames = morphData?.frames || []

  useEffect(() => {
    playRef.current.isPlaying = isPlaying
    playRef.current.speed = speed
  }, [isPlaying, speed])

  useEffect(() => {
    playRef.current.progress = progress
  }, [progress])

  // Current interpolated frame index for HUD telemetry
  const currentIdx = Math.min(frames.length - 1, Math.max(0, Math.floor(progress * Math.max(1, frames.length - 1))))
  const currentFrame = frames[currentIdx] || null

  // Camera preset helper
  const applyCameraPreset = (preset) => {
    setCamPreset(preset)
    const st = sceneStateRef.current
    if (!st) return
    if (preset === 'iso') {
      st.camera.position.set(0.62, 0.62, 0.76)
      st.controls.target.set(0, 0.12, 0)
    } else if (preset === 'top') {
      st.camera.position.set(0.0, 1.05, 0.12)
      st.controls.target.set(0, 0.04, 0)
    } else if (preset === 'side') {
      st.camera.position.set(0.0, 0.34, 0.92)
      st.controls.target.set(0, 0.12, 0)
    }
    st.controls.update()
  }

  // Initialize Three.js scene once
  useEffect(() => {
    const container = mountRef.current
    if (!container) return

    const width = container.clientWidth || 800
    const height = container.clientHeight || 460

    const scene = new THREE.Scene()
    scene.background = new THREE.Color('#090e1a')
    scene.fog = new THREE.Fog('#090e1a', 2.2, 4.5)

    const camera = new THREE.PerspectiveCamera(42, width / height, 0.05, 20)
    camera.position.set(0.62, 0.62, 0.76)

    const renderer = new THREE.WebGLRenderer({ antialias: true, powerPreference: 'high-performance' })
    renderer.setSize(width, height)
    renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2))
    renderer.shadowMap.enabled = true
    renderer.shadowMap.type = THREE.PCFSoftShadowMap
    renderer.toneMapping = THREE.ACESFilmicToneMapping
    renderer.toneMappingExposure = 1.12
    container.innerHTML = ''
    container.appendChild(renderer.domElement)

    const controls = new OrbitControls(camera, renderer.domElement)
    controls.enableDamping = true
    controls.dampingFactor = 0.07
    controls.target.set(0, 0.12, 0)
    controls.minDistance = 0.45
    controls.maxDistance = 2.0
    controls.maxPolarAngle = Math.PI * 0.48

    // Studio lighting
    const hemi = new THREE.HemisphereLight(0xdbeafe, 0x0f172a, 0.85)
    scene.add(hemi)

    const keyLight = new THREE.DirectionalLight(0xffffff, 1.6)
    keyLight.position.set(1.2, 1.8, 1.1)
    keyLight.castShadow = true
    keyLight.shadow.mapSize.set(1024, 1024)
    keyLight.shadow.camera.near = 0.2
    keyLight.shadow.camera.far = 5
    keyLight.shadow.camera.left = -0.8
    keyLight.shadow.camera.right = 0.8
    keyLight.shadow.camera.top = 0.8
    keyLight.shadow.camera.bottom = -0.8
    scene.add(keyLight)

    const rimLight = new THREE.DirectionalLight(0x38bdf8, 0.55)
    rimLight.position.set(-1.1, 0.9, -1.0)
    scene.add(rimLight)

    // Tabletop & subtle grid
    const tableGeo = new THREE.BoxGeometry(0.92, 0.04, 0.74)
    const tableMat = new THREE.MeshStandardMaterial({
      color: '#111827',
      roughness: 0.72,
      metalness: 0.18,
    })
    const tableMesh = new THREE.Mesh(tableGeo, tableMat)
    tableMesh.position.set(0, -0.02, 0)
    tableMesh.receiveShadow = true
    scene.add(tableMesh)

    const tableRim = new THREE.LineSegments(
      new THREE.EdgesGeometry(tableGeo),
      new THREE.LineBasicMaterial({ color: '#1e293b' }),
    )
    tableRim.position.copy(tableMesh.position)
    scene.add(tableRim)

    const grid = new THREE.GridHelper(0.90, 18, '#1e293b', '#141e33')
    grid.position.y = 0.0008
    scene.add(grid)

    const dynamicGroup = new THREE.Group()
    scene.add(dynamicGroup)

    // Trail line
    const trailMax = 120
    const trailPositions = new Float32Array(trailMax * 3)
    const trailGeo = new THREE.BufferGeometry()
    trailGeo.setAttribute('position', new THREE.BufferAttribute(trailPositions, 3))
    const trailMat = new THREE.LineBasicMaterial({ color: '#fbbf24', transparent: true, opacity: 0.65 })
    const trailLine = new THREE.Line(trailGeo, trailMat)
    scene.add(trailLine)

    sceneStateRef.current = {
      scene,
      camera,
      renderer,
      controls,
      dynamicGroup,
      trailGeo,
      trailLine,
      meshes: {},
      rafId: null,
      lastTime: performance.now(),
    }

    const onResize = () => {
      if (!container) return
      const w = container.clientWidth || 800
      const h = container.clientHeight || 460
      camera.aspect = w / h
      camera.updateProjectionMatrix()
      renderer.setSize(w, h)
    }
    window.addEventListener('resize', onResize)

    return () => {
      window.removeEventListener('resize', onResize)
      if (sceneStateRef.current?.rafId) cancelAnimationFrame(sceneStateRef.current.rafId)
      controls.dispose()
      renderer.dispose()
    }
  }, [])

  // Rebuild scene meshes whenever selectedTask or selectedMorph changes
  useEffect(() => {
    const st = sceneStateRef.current
    if (!st || !taskData || !morphData) return

    const { dynamicGroup } = st
    while (dynamicGroup.children.length > 0) {
      dynamicGroup.remove(dynamicGroup.children[0])
    }

    const meshes = { objects: {}, robot: {} }
    const cylGeo = new THREE.CylinderGeometry(1, 1, 1, 18)
    const unitSphere = new THREE.SphereGeometry(1, 16, 16)
    const boxGeo = new THREE.BoxGeometry(1, 1, 1)

    const makeLink = (radius, color, metalness = 0.35, roughness = 0.35) => {
      const m = new THREE.Mesh(
        new THREE.CylinderGeometry(radius, radius, 1, 18),
        new THREE.MeshStandardMaterial({ color, metalness, roughness }),
      )
      m.castShadow = true
      dynamicGroup.add(m)
      return m
    }

    const makeJoint = (radius, color = '#1e293b') => {
      const m = new THREE.Mesh(
        new THREE.SphereGeometry(radius, 18, 18),
        new THREE.MeshStandardMaterial({ color, metalness: 0.5, roughness: 0.3 }),
      )
      m.castShadow = true
      dynamicGroup.add(m)
      return m
    }

    const makeBox = (sx, sy, sz, color) => {
      const m = new THREE.Mesh(
        new THREE.BoxGeometry(sx, sy, sz),
        new THREE.MeshStandardMaterial({ color, metalness: 0.35, roughness: 0.4 }),
      )
      m.castShadow = true
      dynamicGroup.add(m)
      return m
    }

    // Goal zones
    for (const gz of taskData.goal_zones || []) {
      const col = new THREE.Color(gz.rgba[0], gz.rgba[1], gz.rgba[2])
      const disc = new THREE.Mesh(
        new THREE.CylinderGeometry(gz.radius, gz.radius, 0.002, 32),
        new THREE.MeshBasicMaterial({ color: col, transparent: true, opacity: 0.32 }),
      )
      disc.position.copy(mjToThree(gz.pos))
      disc.position.y = 0.0015
      dynamicGroup.add(disc)

      const ring = new THREE.Mesh(
        new THREE.RingGeometry(gz.radius * 0.88, gz.radius * 1.02, 36),
        new THREE.MeshBasicMaterial({ color: col, side: THREE.DoubleSide, transparent: true, opacity: 0.85 }),
      )
      ring.rotation.x = -Math.PI / 2
      ring.position.set(gz.pos[0], 0.0028, -gz.pos[1])
      dynamicGroup.add(ring)
    }

    // Scene objects (cubes)
    for (const obj of taskData.objects_meta || []) {
      const [hx, hy, hz] = obj.half_size
      const col = new THREE.Color(obj.rgba[0], obj.rgba[1], obj.rgba[2])
      const mesh = new THREE.Mesh(
        new THREE.BoxGeometry(2 * hx, 2 * hz, 2 * hy),
        new THREE.MeshStandardMaterial({ color: col, roughness: 0.35, metalness: 0.12 }),
      )
      mesh.castShadow = true
      mesh.receiveShadow = true
      dynamicGroup.add(mesh)
      meshes.objects[obj.name] = mesh
    }

    // Morphology-specific robot visual rig
    if (selectedMorph === 'arm_6dof') {
      meshes.robot = {
        pedestal: makeLink(0.062, '#1e293b', 0.5, 0.4),
        upper: makeLink(0.026, '#0284c7', 0.4, 0.3),
        forearm: makeLink(0.021, '#38bdf8', 0.4, 0.3),
        wrist: makeLink(0.017, '#94a3b8', 0.6, 0.25),
        jShoulder: makeJoint(0.036, '#0f172a'),
        jElbow: makeJoint(0.030, '#0f172a'),
        jWrist: makeJoint(0.024, '#334155'),
        palm: makeBox(0.064, 0.022, 0.032, '#1e293b'),
        fl: makeBox(0.012, 0.048, 0.026, '#e2e8f0'),
        fr: makeBox(0.012, 0.048, 0.026, '#e2e8f0'),
      }
    } else if (selectedMorph === 'gantry_4dof') {
      // Static overhead pillars & Y rails
      const corners = [
        [-0.40, -0.32],
        [0.40, -0.32],
        [-0.40, 0.32],
        [0.40, 0.32],
      ]
      for (const [cx, cy] of corners) {
        const p = makeLink(0.015, '#312e81', 0.5, 0.4)
        positionCylinderBetween(p, mjToThree([cx, cy, 0]), mjToThree([cx, cy, 0.50]))
      }
      for (const ry of [-0.32, 0.32]) {
        const r = makeBox(0.84, 0.026, 0.026, '#4c1d95')
        r.position.copy(mjToThree([0, ry, 0.50]))
      }
      meshes.robot = {
        bridge: makeBox(0.032, 0.032, 0.68, '#7c3aed'),
        carriage: makeBox(0.068, 0.042, 0.068, '#a78bfa'),
        quill: makeLink(0.015, '#ddd6fe', 0.5, 0.3),
        palm: makeBox(0.064, 0.022, 0.032, '#1e293b'),
        fl: makeBox(0.012, 0.048, 0.026, '#e2e8f0'),
        fr: makeBox(0.012, 0.048, 0.026, '#e2e8f0'),
      }
    } else if (selectedMorph === 'planar_2link') {
      meshes.robot = {
        pedestal: makeLink(0.056, '#064e3b', 0.5, 0.4),
        l1: makeLink(0.026, '#059669', 0.4, 0.3),
        l2: makeLink(0.022, '#34d399', 0.4, 0.3),
        quill: makeLink(0.015, '#a7f3d0', 0.5, 0.25),
        j1: makeJoint(0.036, '#065f46'),
        j2: makeJoint(0.030, '#065f46'),
        palm: makeBox(0.064, 0.022, 0.032, '#1e293b'),
        fl: makeBox(0.012, 0.048, 0.026, '#e2e8f0'),
        fr: makeBox(0.012, 0.048, 0.026, '#e2e8f0'),
      }
    } else {
      // Bimanual dual arm
      meshes.robot = {
        lPed: makeLink(0.052, '#431407', 0.5, 0.4),
        lUpper: makeLink(0.022, '#ea580c', 0.4, 0.3),
        lFore: makeLink(0.019, '#fb923c', 0.4, 0.3),
        lWrist: makeLink(0.015, '#fdba74', 0.5, 0.3),
        lJ1: makeJoint(0.030, '#7c2d12'),
        lJ2: makeJoint(0.026, '#7c2d12'),
        lPalm: makeBox(0.058, 0.020, 0.028, '#1e293b'),
        lFl: makeBox(0.011, 0.046, 0.024, '#e2e8f0'),
        lFr: makeBox(0.011, 0.046, 0.024, '#e2e8f0'),

        rPed: makeLink(0.052, '#4c0519', 0.5, 0.4),
        rUpper: makeLink(0.022, '#e11d48', 0.4, 0.3),
        rFore: makeLink(0.019, '#fb7185', 0.4, 0.3),
        rWrist: makeLink(0.015, '#fda4af', 0.5, 0.3),
        rJ1: makeJoint(0.030, '#881337'),
        rJ2: makeJoint(0.026, '#881337'),
        rPalm: makeBox(0.058, 0.020, 0.028, '#1e293b'),
        rFl: makeBox(0.011, 0.046, 0.024, '#e2e8f0'),
        rFr: makeBox(0.011, 0.046, 0.024, '#e2e8f0'),
      }
    }

    // Active EE beacon
    meshes.eeBeacon = new THREE.Mesh(
      new THREE.SphereGeometry(0.010, 14, 14),
      new THREE.MeshBasicMaterial({ color: '#fbbf24' }),
    )
    dynamicGroup.add(meshes.eeBeacon)

    st.meshes = meshes
    // Suppress unused helper warnings
    void cylGeo
    void unitSphere
    void boxGeo
  }, [selectedTask, selectedMorph, taskData, morphData])

  // Animation & frame update loop
  useEffect(() => {
    const st = sceneStateRef.current
    if (!st || !frames.length) return

    let uiSyncAccum = 0
    const renderFrame = (now) => {
      st.rafId = requestAnimationFrame(renderFrame)
      const dt = Math.min(0.05, (now - st.lastTime) / 1000)
      st.lastTime = now

      if (playRef.current.isPlaying) {
        let nextP = playRef.current.progress + dt * 0.14 * playRef.current.speed
        if (nextP >= 1.0) nextP = 0.0
        playRef.current.progress = nextP
        uiSyncAccum += dt
        if (uiSyncAccum >= 0.05) {
          uiSyncAccum = 0
          setProgress(nextP)
        }
      }

      const fFloat = playRef.current.progress * (frames.length - 1)
      const i0 = Math.min(frames.length - 1, Math.floor(fFloat))
      const i1 = Math.min(frames.length - 1, i0 + 1)
      const alpha = fFloat - i0
      const f0 = frames[i0]
      const f1 = frames[i1]
      const { meshes } = st

      if (f0 && f1 && meshes?.robot) {
        const L = (name) => lerpVec3(f0.links[name], f1.links[name], alpha)
        const r = meshes.robot

        if (selectedMorph === 'arm_6dof' && f0.links.link2_upper) {
          const base = L('base_pedestal')
          const sh = L('link2_upper')
          const el = L('link3_forearm')
          const wr = L('link4_wrist_p')
          const gb = L('gripper_base')
          positionCylinderBetween(r.pedestal, base, sh)
          positionCylinderBetween(r.upper, sh, el)
          positionCylinderBetween(r.forearm, el, wr)
          positionCylinderBetween(r.wrist, wr, gb)
          r.jShoulder.position.copy(sh)
          r.jElbow.position.copy(el)
          r.jWrist.position.copy(wr)
          r.palm.position.copy(gb)
          r.fl.position.copy(L('finger_left'))
          r.fr.position.copy(L('finger_right'))
        } else if (selectedMorph === 'gantry_4dof' && f0.links.gantry_bridge_x) {
          const br = L('gantry_bridge_x')
          const ca = L('gantry_carriage_y')
          const gb = L('gripper_base')
          r.bridge.position.set(br.x, br.y, 0)
          r.carriage.position.copy(ca)
          positionCylinderBetween(r.quill, ca, gb)
          r.palm.position.copy(gb)
          r.fl.position.copy(L('finger_left'))
          r.fr.position.copy(L('finger_right'))
        } else if (selectedMorph === 'planar_2link' && f0.links.scara_link1) {
          const base = L('scara_base')
          const s1 = L('scara_link1')
          const s2 = L('scara_link2')
          const sq = L('scara_quill')
          const gb = L('gripper_base')
          const topQuill = new THREE.Vector3(sq.x, s2.y, sq.z)
          positionCylinderBetween(r.pedestal, base, s1)
          positionCylinderBetween(r.l1, s1, new THREE.Vector3(s2.x, s1.y, s2.z))
          positionCylinderBetween(r.l2, s2, topQuill)
          positionCylinderBetween(r.quill, topQuill, gb)
          r.j1.position.copy(s1)
          r.j2.position.copy(s2)
          r.palm.position.copy(gb)
          r.fl.position.copy(L('finger_left'))
          r.fr.position.copy(L('finger_right'))
        } else if (selectedMorph === 'bimanual_dual' && f0.links.left_link2) {
          const lp = L('left_pedestal')
          const l2 = L('left_link2')
          const l3 = L('left_link3')
          const lw = L('left_wrist')
          const lg = L('left_gripper_base')
          positionCylinderBetween(r.lPed, lp, l2)
          positionCylinderBetween(r.lUpper, l2, l3)
          positionCylinderBetween(r.lFore, l3, lw)
          positionCylinderBetween(r.lWrist, lw, lg)
          r.lJ1.position.copy(l2)
          r.lJ2.position.copy(l3)
          r.lPalm.position.copy(lg)
          r.lFl.position.copy(L('left_finger_left'))
          r.lFr.position.copy(L('left_finger_right'))

          const rp = L('right_pedestal')
          const r2 = L('right_link2')
          const r3 = L('right_link3')
          const rw = L('right_wrist')
          const rg = L('right_gripper_base')
          positionCylinderBetween(r.rPed, rp, r2)
          positionCylinderBetween(r.rUpper, r2, r3)
          positionCylinderBetween(r.rFore, r3, rw)
          positionCylinderBetween(r.rWrist, rw, rg)
          r.rJ1.position.copy(r2)
          r.rJ2.position.copy(r3)
          r.rPalm.position.copy(rg)
          r.rFl.position.copy(L('right_finger_left'))
          r.rFr.position.copy(L('right_finger_right'))
        }

        // Update objects
        for (const [objName, mesh] of Object.entries(meshes.objects)) {
          const o0 = f0.objects?.[objName]
          const o1 = f1.objects?.[objName]
          if (o0 && o1) {
            mesh.position.copy(lerpVec3(o0.pos, o1.pos, alpha))
            const q0 = mjQuatToThree(o0.quat)
            const q1 = mjQuatToThree(o1.quat)
            mesh.quaternion.copy(q0.slerp(q1, alpha))
          }
        }

        // Update EE beacon + trail
        const eePos = lerpVec3(f0.ee, f1.ee, alpha)
        meshes.eeBeacon.position.copy(eePos)

        const posAttr = st.trailGeo.attributes.position
        const count = Math.min(i0 + 1, 120)
        for (let k = 0; k < count; k++) {
          const idx = Math.floor((k / Math.max(1, count - 1)) * i0)
          const p = mjToThree(frames[idx].ee)
          posAttr.setXYZ(k, p.x, p.y, p.z)
        }
        st.trailGeo.setDrawRange(0, count)
        posAttr.needsUpdate = true
      }

      st.controls.update()
      st.renderer.render(st.scene, st.camera)
    }

    st.lastTime = performance.now()
    st.rafId = requestAnimationFrame(renderFrame)
    return () => {
      if (st.rafId) cancelAnimationFrame(st.rafId)
    }
  }, [frames, selectedMorph, selectedTask])

  return (
    <div className="rounded-2xl border border-slate-800/90 bg-[#0c1220] shadow-2xl overflow-hidden">
      {/* Top Bar: Task Selector + Camera Presets */}
      <div className="flex flex-wrap items-center justify-between gap-3 px-4 py-3 border-b border-slate-800/80 bg-slate-900/60">
        <div className="flex flex-wrap items-center gap-1.5">
          <span className="text-[11px] font-semibold uppercase tracking-wider text-slate-400 mr-1.5">
            Task:
          </span>
          {taskKeys.map((tk) => (
            <button
              key={tk}
              onClick={() => {
                setSelectedTask(tk)
                setProgress(0)
                playRef.current.progress = 0
              }}
              className={`px-3 py-1 rounded-full text-xs font-medium transition-all ${
                selectedTask === tk
                  ? 'bg-emerald-500/20 text-emerald-300 border border-emerald-500/50 shadow-sm'
                  : 'bg-slate-800/70 text-slate-400 border border-slate-700/60 hover:text-slate-200 hover:border-slate-600'
              }`}
            >
              {TASK_LABELS[tk] || tk}
            </button>
          ))}
        </div>

        <div className="flex items-center gap-1.5">
          <Camera className="w-3.5 h-3.5 text-slate-500 mr-1" />
          {['iso', 'top', 'side'].map((cp) => (
            <button
              key={cp}
              onClick={() => applyCameraPreset(cp)}
              className={`px-2.5 py-1 rounded text-[11px] font-mono uppercase transition ${
                camPreset === cp
                  ? 'bg-sky-500/20 text-sky-300 border border-sky-500/40'
                  : 'bg-slate-800/60 text-slate-400 hover:text-slate-200 border border-slate-700/50'
              }`}
            >
              {cp}
            </button>
          ))}
        </div>
      </div>

      {/* Morphology Switcher Cards (4 Distinct Robots) */}
      <div className="grid grid-cols-2 lg:grid-cols-4 gap-2 p-3 border-b border-slate-800/80 bg-[#0a0f1c]">
        {MORPH_ORDER.map((m) => {
          const info = MORPH_INFO[m]
          const mRes = taskData?.morphologies?.[m]
          const active = selectedMorph === m
          return (
            <button
              key={m}
              onClick={() => setSelectedMorph(m)}
              className={`text-left p-2.5 rounded-xl border transition-all ${
                active
                  ? 'bg-slate-800/90 border-emerald-400/60 shadow-lg shadow-emerald-950/30'
                  : 'bg-slate-900/50 border-slate-800 hover:border-slate-700'
              }`}
            >
              <div className="flex items-center justify-between gap-1 mb-1">
                <span className="flex items-center gap-1.5 text-xs font-bold text-slate-100">
                  <span
                    className="inline-block w-2.5 h-2.5 rounded-full"
                    style={{ backgroundColor: info.accent }}
                  />
                  {info.label}
                </span>
                <span
                  className={`text-[9px] font-mono px-1.5 py-0.5 rounded font-semibold ${
                    info.badge === 'SOURCE'
                      ? 'bg-sky-500/20 text-sky-300'
                      : 'bg-emerald-500/20 text-emerald-300'
                  }`}
                >
                  {info.badge}
                </span>
              </div>
              <div className="flex items-center justify-between text-[11px] text-slate-400">
                <span className="truncate">{info.dof}</span>
                {mRes && (
                  <span className={`font-mono font-semibold ${mRes.success ? 'text-emerald-400' : 'text-rose-400'}`}>
                    {mRes.success ? 'PASS' : 'FAIL'} · {mRes.critic_score.toFixed(2)}
                  </span>
                )}
              </div>
            </button>
          )
        })}
      </div>

      {/* Main Split: 3D Viewport + Live Physics Critic Telemetry */}
      <div className="grid grid-cols-1 lg:grid-cols-12">
        <div className="lg:col-span-8 relative bg-[#090e1a]">
          <div ref={mountRef} className="w-full h-[380px] sm:h-[440px] cursor-grab active:cursor-grabbing" />

          {/* Floating Overlay Badge */}
          <div className="absolute top-3 left-3 pointer-events-none flex flex-col gap-1.5">
            <div className="inline-flex items-center gap-2 px-3 py-1.5 rounded-lg bg-slate-950/80 backdrop-blur-md border border-slate-800/90 text-xs">
              <Cpu className="w-3.5 h-3.5 text-emerald-400" />
              <span className="font-mono text-slate-200">{currentFrame?.action || 'init'}</span>
            </div>
            <div className="inline-flex items-center gap-1.5 px-2.5 py-1 rounded-md bg-slate-950/75 backdrop-blur-md border border-slate-800/80 text-[11px] text-slate-400">
              Drag to orbit · Scroll to zoom · Real MuJoCo 3D Physics
            </div>
          </div>

          {morphData && (
            <div className="absolute top-3 right-3 pointer-events-none">
              <div
                className={`inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg backdrop-blur-md border text-xs font-semibold ${
                  morphData.success
                    ? 'bg-emerald-950/80 border-emerald-500/50 text-emerald-300'
                    : 'bg-rose-950/80 border-rose-500/50 text-rose-300'
                }`}
              >
                {morphData.success ? (
                  <CheckCircle2 className="w-4 h-4" />
                ) : (
                  <XCircle className="w-4 h-4" />
                )}
                {morphData.success ? 'Task Succeeded' : 'Task Failed'}
              </div>
            </div>
          )}
        </div>

        {/* Right Telemetry Panel */}
        <div className="lg:col-span-4 border-t lg:border-t-0 lg:border-l border-slate-800/80 p-4 flex flex-col justify-between bg-[#0b1120]">
          <div className="space-y-4">
            <div className="flex items-center justify-between">
              <h3 className="text-xs font-bold uppercase tracking-wider text-slate-300 flex items-center gap-1.5">
                <Activity className="w-3.5 h-3.5 text-emerald-400" />
                Privileged-Physics Telemetry
              </h3>
              <span className="text-[11px] font-mono text-slate-400">
                step {currentFrame?.step ?? 0} / {morphData?.sim_steps ?? 0}
              </span>
            </div>

            {/* Critic Score Meter */}
            <div className="p-3 rounded-xl bg-slate-900/70 border border-slate-800">
              <div className="flex items-baseline justify-between mb-1.5">
                <span className="text-xs text-slate-400">Privileged-Physics Critic Score</span>
                <span className="text-lg font-mono font-bold text-emerald-400">
                  {(currentFrame?.critic_score ?? 0).toFixed(3)}
                </span>
              </div>
              <div className="w-full h-2.5 rounded-full bg-slate-800 overflow-hidden">
                <div
                  className="h-full rounded-full bg-gradient-to-r from-sky-500 via-emerald-400 to-teal-300 transition-all duration-75"
                  style={{ width: `${Math.min(100, (currentFrame?.critic_score ?? 0) * 100)}%` }}
                />
              </div>
              {/* Mini SVG Sparkline of critic trajectory */}
              {frames.length > 2 && (
                <svg viewBox="0 0 220 42" className="w-full h-10 mt-2.5 overflow-visible">
                  <polyline
                    fill="none"
                    stroke="#34d399"
                    strokeWidth="2"
                    points={frames
                      .map((f, idx) => {
                        const x = (idx / (frames.length - 1)) * 220
                        const y = 38 - Math.min(1, Math.max(0, f.critic_score)) * 34
                        return `${x.toFixed(1)},${y.toFixed(1)}`
                      })
                      .join(' ')}
                  />
                  <circle
                    cx={(currentIdx / Math.max(1, frames.length - 1)) * 220}
                    cy={38 - Math.min(1, Math.max(0, currentFrame?.critic_score ?? 0)) * 34}
                    r="3.8"
                    fill="#fbbf24"
                  />
                </svg>
              )}
            </div>

            {/* Live Sensor Grid */}
            <div className="grid grid-cols-2 gap-2.5">
              <div className="p-2.5 rounded-xl bg-slate-900/70 border border-slate-800">
                <div className="text-[11px] text-slate-400">Contact Force</div>
                <div className="text-base font-mono font-semibold text-amber-300 mt-0.5">
                  {(currentFrame?.contact_force ?? 0).toFixed(1)} N
                </div>
                <div className="text-[10px] text-slate-500">
                  Peak: {(morphData?.max_contact_force ?? 0).toFixed(1)} N
                </div>
              </div>
              <div className="p-2.5 rounded-xl bg-slate-900/70 border border-slate-800">
                <div className="text-[11px] text-slate-400">Gripper State</div>
                <div className="text-base font-mono font-semibold text-sky-300 mt-0.5">
                  {(currentFrame?.gripper_open ?? 1) > 0.5 ? 'OPEN' : 'GRASP'}
                </div>
                <div className="text-[10px] text-slate-500">
                  Aperture: {Math.round((currentFrame?.gripper_open ?? 1) * 100)}%
                </div>
              </div>
            </div>

            {/* EE 3D Coordinates */}
            <div className="p-2.5 rounded-xl bg-slate-900/70 border border-slate-800">
              <div className="text-[11px] text-slate-400 mb-1">End-Effector World Pose (m)</div>
              <div className="grid grid-cols-3 gap-2 font-mono text-xs">
                <div className="bg-slate-950/70 px-2 py-1 rounded text-slate-200">
                  X: {(currentFrame?.ee?.[0] ?? 0).toFixed(3)}
                </div>
                <div className="bg-slate-950/70 px-2 py-1 rounded text-slate-200">
                  Y: {(currentFrame?.ee?.[1] ?? 0).toFixed(3)}
                </div>
                <div className="bg-slate-950/70 px-2 py-1 rounded text-slate-200">
                  Z: {(currentFrame?.ee?.[2] ?? 0).toFixed(3)}
                </div>
              </div>
            </div>

            <button
              onClick={() => setShowCode((v) => !v)}
              className="w-full flex items-center justify-center gap-2 px-3 py-2 rounded-xl bg-slate-800/80 hover:bg-slate-800 border border-slate-700 text-xs font-medium text-slate-200 transition"
            >
              <Code2 className="w-4 h-4 text-emerald-400" />
              {showCode ? 'Hide' : 'Inspect'} Shared 22-Primitive Program
            </button>
          </div>

          <div className="mt-4 pt-3 border-t border-slate-800/80 text-[11px] text-slate-400 leading-relaxed">
            <strong className="text-slate-200">Zero-Shot Invariance:</strong> All 4 robots execute the{' '}
            <em>exact same Python program</em> learned solely on the 6-DoF Arm.
          </div>
        </div>
      </div>

      {/* Expandable Shared Python Program */}
      {showCode && taskData?.program_code && (
        <div className="border-t border-slate-800 bg-[#070b14] p-4">
          <div className="flex items-center justify-between mb-2">
            <span className="text-xs font-mono text-emerald-400">
              captain_policy_{selectedTask}.py — Frozen Program Executed Across All 4 Morphologies
            </span>
            <span className="text-[11px] font-mono text-slate-500">
              {morphData?.num_primitive_calls ?? 0} primitive calls
            </span>
          </div>
          <pre className="text-xs font-mono text-slate-200 overflow-x-auto leading-relaxed bg-slate-950/80 p-3.5 rounded-xl border border-slate-800/80">
            {taskData.program_code}
          </pre>
        </div>
      )}

      {/* Playback Controls Footer */}
      <div className="flex flex-wrap items-center gap-3 px-4 py-3 border-t border-slate-800/80 bg-slate-900/60">
        <div className="flex items-center gap-1.5">
          <button
            onClick={() => {
              const p = Math.max(0, progress - 0.05)
              setProgress(p)
              playRef.current.progress = p
              setIsPlaying(false)
            }}
            className="p-1.5 rounded-lg bg-slate-800 hover:bg-slate-700 text-slate-300"
            title="Step back"
          >
            <SkipBack className="w-4 h-4" />
          </button>
          <button
            onClick={() => setIsPlaying((v) => !v)}
            className="flex items-center gap-1.5 px-3.5 py-1.5 rounded-lg bg-emerald-500 hover:bg-emerald-400 text-slate-950 font-semibold text-xs transition"
          >
            {isPlaying ? <Pause className="w-3.5 h-3.5" /> : <Play className="w-3.5 h-3.5" />}
            {isPlaying ? 'Pause' : 'Play'}
          </button>
          <button
            onClick={() => {
              const p = Math.min(1, progress + 0.05)
              setProgress(p)
              playRef.current.progress = p
              setIsPlaying(false)
            }}
            className="p-1.5 rounded-lg bg-slate-800 hover:bg-slate-700 text-slate-300"
            title="Step forward"
          >
            <SkipForward className="w-4 h-4" />
          </button>
          <button
            onClick={() => {
              setProgress(0)
              playRef.current.progress = 0
              setIsPlaying(true)
            }}
            className="p-1.5 rounded-lg bg-slate-800 hover:bg-slate-700 text-slate-300"
            title="Restart"
          >
            <RotateCcw className="w-4 h-4" />
          </button>
        </div>

        <input
          type="range"
          min={0}
          max={1}
          step={0.002}
          value={progress}
          onChange={(e) => {
            const v = parseFloat(e.target.value)
            setProgress(v)
            playRef.current.progress = v
          }}
          className="flex-1 accent-emerald-400 h-1.5 bg-slate-800 rounded-lg cursor-pointer"
        />

        <div className="flex items-center gap-1">
          {[0.5, 1.0, 2.0].map((sp) => (
            <button
              key={sp}
              onClick={() => setSpeed(sp)}
              className={`px-2 py-1 rounded text-[11px] font-mono ${
                speed === sp
                  ? 'bg-emerald-500/20 text-emerald-300 border border-emerald-500/40'
                  : 'bg-slate-800 text-slate-400 hover:text-slate-200'
              }`}
            >
              {sp}x
            </button>
          ))}
        </div>
      </div>
    </div>
  )
}
