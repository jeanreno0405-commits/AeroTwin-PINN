
import { Canvas } from '@react-three/fiber'
import {
  OrbitControls,
  Environment,
  Grid,
} from '@react-three/drei'
import { useMemo, useState, useEffect, useCallback } from 'react'
import * as THREE from 'three'

const API_URL = 'http://127.0.0.1:8000/api/predict'

function getThermalColor(temperature) {
  const normalized = THREE.MathUtils.clamp(
    (temperature - 100) / 400,
    0,
    1
  )

  const color = new THREE.Color()

  if (normalized < 0.33) {
    color.set('#2563eb').lerp(
      new THREE.Color('#22c55e'),
      normalized / 0.33
    )
  } else if (normalized < 0.66) {
    color.set('#22c55e').lerp(
      new THREE.Color('#facc15'),
      (normalized - 0.33) / 0.33
    )
  } else {
    color.set('#facc15').lerp(
      new THREE.Color('#ef4444'),
      (normalized - 0.66) / 0.34
    )
  }

  return color
}

function TurbineBlade({ simulationTime, onPrediction }) {
  const geometry = useMemo(() => {
    const shape = new THREE.Shape()

    shape.moveTo(-0.45, -1.8)
    shape.bezierCurveTo(-0.7, -0.7, -0.35, 0.8, 0.45, 1.8)
    shape.bezierCurveTo(0.65, 1.0, 0.35, -0.8, -0.45, -1.8)

    const geo = new THREE.ExtrudeGeometry(shape, {
      depth: 0.22,
      bevelEnabled: false,
      curveSegments: 32,
    })

    geo.center()

    return geo
  }, [])

  const [temperatures, setTemperatures] = useState([])

  useEffect(() => {
    let cancelled = false

    const timer = setTimeout(async () => {
      try {
        onPrediction('Loading')

        const positions = geometry.attributes.position
        const points = []

        for (let i = 0; i < positions.count; i++) {
          points.push({
            x: positions.getX(i) * 5,
            y: positions.getY(i) * 2.5,
            z: positions.getZ(i) * 5,
            time: simulationTime,
          })
        }

        if (points.length > 10000) {
          throw new Error('Too many vertices for one prediction request.')
        }

        const response = await fetch(API_URL, {
          method: 'POST',
          headers: {
            'Content-Type': 'application/json',
          },
          body: JSON.stringify({ points }),
        })

        if (!response.ok) {
          throw new Error(`Prediction API error: ${response.status}`)
        }

        const result = await response.json()

        if (cancelled) return

        const predictedTemperatures = result.predictions.map(
          (item) => item.temperature
        )

        setTemperatures(predictedTemperatures)

        onPrediction('Online', result.temperature_range)
      } catch (error) {
        if (!cancelled) {
          onPrediction('Error', null, error.message)
        }
      }
    }, 300)

    return () => {
      cancelled = true
      clearTimeout(timer)
    }
  }, [geometry, simulationTime, onPrediction])

  const coloredGeometry = useMemo(() => {
    const geo = geometry.clone()

    if (temperatures.length === geo.attributes.position.count) {
      const colors = new Float32Array(temperatures.length * 3)

      temperatures.forEach((temperature, index) => {
        const color = getThermalColor(temperature)

        colors[index * 3] = color.r
        colors[index * 3 + 1] = color.g
        colors[index * 3 + 2] = color.b
      })

      geo.setAttribute(
        'color',
        new THREE.BufferAttribute(colors, 3)
      )
    }

    return geo
  }, [geometry, temperatures])

  useEffect(() => {
    return () => {
      coloredGeometry.dispose()
    }
  }, [coloredGeometry])

  return (
    <group rotation={[0.2, 0, -0.15]}>
      <mesh geometry={coloredGeometry} castShadow receiveShadow>
        <meshStandardMaterial
          vertexColors={temperatures.length > 0}
          color={temperatures.length > 0 ? '#ffffff' : '#64748b'}
          metalness={0.5}
          roughness={0.35}
          side={THREE.DoubleSide}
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

function ThermalScene({ simulationTime, onPrediction }) {
  return (
    <>
      <ambientLight intensity={1} />

      <directionalLight position={[5, 8, 5]} intensity={2} />
      <pointLight position={[-4, 2, 3]} intensity={1} />

      <TurbineBlade
        simulationTime={simulationTime}
        onPrediction={onPrediction}
      />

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
  const [simulationTime, setSimulationTime] = useState(0)
  const [predictionStatus, setPredictionStatus] = useState('Loading')
  const [temperatureRange, setTemperatureRange] = useState(null)
  const [errorMessage, setErrorMessage] = useState('')

  const handlePrediction = useCallback(
    (status, range = null, error = '') => {
      setPredictionStatus(status)

      if (range) {
        setTemperatureRange(range)
      }

      if (error) {
        setErrorMessage(error)
      } else {
        setErrorMessage('')
      }
    },
    []
  )

  return (
    <div className="w-full space-y-4">

      {/* Header */}

      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h3 className="text-lg font-semibold text-white">
            3D Turbine Thermal Simulator
          </h3>

          <p className="text-xs text-slate-400">
            Live temperature predictions from the trained 3D PINN
          </p>
        </div>

        <span
          className={`rounded-lg px-3 py-2 text-xs ${
            predictionStatus === 'Online'
              ? 'bg-emerald-500/10 text-emerald-400'
              : predictionStatus === 'Error'
                ? 'bg-red-500/10 text-red-400'
                : 'bg-amber-500/10 text-amber-400'
          }`}
        >
          PINN {predictionStatus}
        </span>
      </div>

      {/* 3D Turbine Visualization */}

      <div className="h-[460px] overflow-hidden rounded-xl border border-slate-700 bg-[#080d18]">

        <Canvas
          shadows
          camera={{ position: [5, 4, 6], fov: 45 }}
          dpr={[1, 1.5]}
        >
          <ThermalScene
            simulationTime={simulationTime}
            onPrediction={handlePrediction}
          />
        </Canvas>

      </div>

      {/* Simulation Time Control */}

      <div className="rounded-xl border border-slate-800 bg-[#101a2b] p-4">

        <div className="mb-3 flex justify-between text-sm">
          <span className="text-slate-400">
            Simulation time
          </span>

          <span className="font-semibold text-cyan-400">
            {simulationTime.toFixed(2)}
          </span>
        </div>

        <input
          type="range"
          min="0"
          max="1"
          step="0.01"
          value={simulationTime}
          onChange={(event) =>
            setSimulationTime(Number(event.target.value))
          }
          className="w-full accent-cyan-400"
        />

        <div className="mt-3 flex justify-between text-xs text-slate-400">
          <span>Initial state (0)</span>
          <span>Final state (1)</span>
        </div>

      </div>

      {/* Temperature Statistics */}

      <div className="grid grid-cols-1 gap-3 sm:grid-cols-2">

        <div className="rounded-xl border border-slate-800 bg-[#101a2b] p-4">
          <p className="text-xs text-slate-400">
            Minimum predicted temperature
          </p>

          <p className="mt-2 text-2xl font-bold text-cyan-400">
            {temperatureRange
              ? `${temperatureRange.minimum.toFixed(2)} \u00B0C`
              : '--'}
          </p>
        </div>

        <div className="rounded-xl border border-slate-800 bg-[#101a2b] p-4">
          <p className="text-xs text-slate-400">
            Maximum predicted temperature
          </p>

          <p className="mt-2 text-2xl font-bold text-red-400">
            {temperatureRange
              ? `${temperatureRange.maximum.toFixed(2)} \u00B0C`
              : '--'}
          </p>
        </div>

      </div>

      {/* Error Message */}

      {errorMessage && (
        <div className="rounded-lg border border-red-500/20 bg-red-500/10 p-3 text-sm text-red-400">
          {errorMessage}
        </div>
      )}

      {/* Data Disclaimer */}

      <p className="text-xs text-slate-500">
        Temperatures are model predictions from a synthetic-data-trained PINN,
        not experimentally validated turbine measurements.
      </p>

    </div>
  )
}
