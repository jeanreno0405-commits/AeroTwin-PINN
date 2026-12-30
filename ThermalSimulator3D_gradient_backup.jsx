import { Canvas } from '@react-three/fiber'
import {
  OrbitControls,
  Environment,
  Grid,
} from '@react-three/drei'
import { useMemo, useState } from 'react'
import * as THREE from 'three'

function thermalColor(value) {
  const hue = (1 - value) * 240
  return new THREE.Color().setHSL(hue / 360, 0.95, 0.52)
}

function TurbineBlade({ temperature }) {
  const geometry = useMemo(() => {
    const shape = new THREE.Shape()

    shape.moveTo(-0.45, -1.8)
    shape.bezierCurveTo(-0.7, -0.7, -0.35, 0.8, 0.45, 1.8)
    shape.bezierCurveTo(0.65, 1.0, 0.35, -0.8, -0.45, -1.8)

    const geo = new THREE.ExtrudeGeometry(shape, {
      depth: 0.22,
      bevelEnabled: true,
      bevelSegments: 4,
      bevelSize: 0.06,
      bevelThickness: 0.06,
      steps: 1,
      curveSegments: 32,
    })

    geo.center()
    geo.computeVertexNormals()

    return geo
  }, [])

  const materialColor = thermalColor(temperature)

  return (
    <group rotation={[0.2, 0, -0.15]}>
      <mesh geometry={geometry} castShadow receiveShadow>
        <meshStandardMaterial
          color={materialColor}
          metalness={0.65}
          roughness={0.3}
        />
      </mesh>

      <mesh position={[0, -1.9, 0]}>
        <cylinderGeometry args={[0.18, 0.18, 0.3, 32]} />
        <meshStandardMaterial
          color="#94a3b8"
          metalness={0.8}
          roughness={0.25}
        />
      </mesh>
    </group>
  )
}

function ThermalScene({ temperature }) {
  return (
    <>
      <ambientLight intensity={1} />

      <directionalLight
        position={[5, 8, 5]}
        intensity={2}
        castShadow
      />

      <pointLight position={[-4, 2, 3]} intensity={1} />

      <TurbineBlade temperature={temperature} />

      <Grid
        infiniteGrid
        fadeDistance={15}
        sectionColor="#164e63"
        cellColor="#1e293b"
      />

      <Environment preset="city" />

      <OrbitControls
        enablePan
        enableZoom
        enableRotate
      />
    </>
  )
}

export default function ThermalSimulator3D() {
  const [temperature, setTemperature] = useState(0.65)

  return (
    <div className="w-full space-y-4">

      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h3 className="text-lg font-semibold text-white">
            3D Turbine Thermal Simulator
          </h3>

          <p className="text-xs text-slate-400">
            Curved turbine-blade-inspired geometry
          </p>
        </div>

        <span className="rounded-lg bg-cyan-500/10 px-3 py-2 text-xs text-cyan-400">
          Interactive 3D
        </span>
      </div>

      <div className="h-[460px] overflow-hidden rounded-xl border border-slate-700 bg-[#080d18]">
        <Canvas
          shadows
          camera={{ position: [5, 4, 6], fov: 45 }}
        >
          <ThermalScene temperature={temperature} />
        </Canvas>
      </div>

      <div className="rounded-xl border border-slate-800 bg-[#101a2b] p-4">

        <div className="mb-3 flex justify-between text-sm">
          <span className="text-slate-400">
            Thermal intensity
          </span>

          <span className="font-semibold text-cyan-400">
            {Math.round(temperature * 100)}%
          </span>
        </div>

        <input
          type="range"
          min="0"
          max="1"
          step="0.01"
          value={temperature}
          onChange={(event) =>
            setTemperature(Number(event.target.value))
          }
          className="w-full accent-cyan-400"
        />

        <div className="mt-2 flex justify-between text-xs text-slate-500">
          <span>Cold · Blue</span>
          <span>Hot · Red</span>
        </div>

      </div>

    </div>
  )
}