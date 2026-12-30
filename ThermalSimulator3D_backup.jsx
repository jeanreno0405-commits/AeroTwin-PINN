import { Canvas } from '@react-three/fiber'
import {
  OrbitControls,
  Environment,
  Grid,
} from '@react-three/drei'
import { useState } from 'react'

function thermalColor(value) {
  const hue = (1 - value) * 240
  return `hsl(${hue}, 95%, 52%)`
}

function TurbineBlade({ temperature }) {
  return (
    <group>
      {/* Main turbine blade */}
      <mesh>
        <boxGeometry args={[1.2, 0.25, 3.5, 16, 8, 24]} />
        <meshStandardMaterial
          color={thermalColor(temperature)}
          roughness={0.35}
          metalness={0.45}
        />
      </mesh>

      {/* Blade tip */}
      <mesh position={[0, 0, 1.85]}>
        <sphereGeometry args={[0.13, 24, 24]} />
        <meshStandardMaterial color="#f97316" />
      </mesh>
    </group>
  )
}

function ThermalScene({ temperature }) {
  return (
    <>
      <ambientLight intensity={1.2} />

      <directionalLight position={[5, 8, 5]} intensity={2} />

      <TurbineBlade temperature={temperature} />

      <Grid
        infiniteGrid
        fadeDistance={15}
        sectionColor="#164e63"
        cellColor="#1e293b"
      />

      <Environment preset="city" />

      <OrbitControls enablePan enableZoom enableRotate />
    </>
  )
}

export default function ThermalSimulator3D() {
  const [temperature, setTemperature] = useState(0.65)

  return (
    <div className="w-full space-y-4">
      <div>
        <h3 className="text-lg font-semibold text-white">
          Interactive 3D Thermal Model
        </h3>
        <p className="text-xs text-slate-400">
          Turbine-blade-inspired geometry · Illustrative thermal colour
        </p>
      </div>

      <div className="h-[420px] overflow-hidden rounded-xl border border-slate-700 bg-[#080d18]">
        <Canvas camera={{ position: [5, 4, 6], fov: 45 }}>
          <ThermalScene temperature={temperature} />
        </Canvas>
      </div>

      <div className="rounded-xl border border-slate-800 bg-[#101a2b] p-4">
        <div className="mb-3 flex justify-between text-sm">
          <span className="text-slate-400">Thermal intensity</span>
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
          <span>Cold</span>
          <span>Hot</span>
        </div>
      </div>
    </div>
  )
}