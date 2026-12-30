import { useEffect, useState } from "react";
import {
  BarChart,
  Bar,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
  ResponsiveContainer,
  Legend,
} from "recharts";
import {
  Activity,
  Thermometer,
  Target,
  TrendingUp,
  Download,
  RefreshCw,
  AlertTriangle,
  Database,
} from "lucide-react";

const API = "http://127.0.0.1:8000/api/analytics";

export default function SensorAnalytics() {
  const [metrics, setMetrics] = useState(null);
  const [distribution, setDistribution] = useState([]);
  const [hotspots, setHotspots] = useState([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState("");

  const fetchAnalytics = async () => {
    setLoading(true);
    setError("");

    try {
      const [metricsResponse, distributionResponse, hotspotsResponse] =
        await Promise.all([
          fetch(`${API}/metrics`),
          fetch(`${API}/distribution`),
          fetch(`${API}/hotspots?limit=20`),
        ]);

      if (
        !metricsResponse.ok ||
        !distributionResponse.ok ||
        !hotspotsResponse.ok
      ) {
        throw new Error("Unable to retrieve analytics from the backend.");
      }

      const [metricsData, distributionData, hotspotsData] =
        await Promise.all([
          metricsResponse.json(),
          distributionResponse.json(),
          hotspotsResponse.json(),
        ]);

      setMetrics(metricsData);
      setDistribution(distributionData);
      setHotspots(hotspotsData);
    } catch (err) {
      setError(err.message || "Something went wrong.");
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    fetchAnalytics();
  }, []);

  const downloadCSV = () => {
    window.location.href = `${API}/export`;
  };

  const metricCards = [
    {
      title: "Mean Absolute Error",
      value: metrics ? `${metrics.mae} °C` : "--",
      icon: Target,
      description: "Average absolute prediction error",
    },
    {
      title: "Root Mean Squared Error",
      value: metrics ? `${metrics.rmse} °C` : "--",
      icon: Activity,
      description: "Penalizes larger prediction errors",
    },
    {
      title: "R² Score",
      value: metrics ? metrics.r2 : "--",
      icon: TrendingUp,
      description: "Model fit on full synthetic dataset",
    },
    {
      title: "Dataset Samples",
      value: metrics ? metrics.samples.toLocaleString() : "--",
      icon: Database,
      description: "Synthetic thermal observations",
    },
  ];

  if (loading) {
    return (
      <div className="rounded-xl border border-white/10 bg-[#111827] p-10 text-center text-gray-300">
        <RefreshCw className="mx-auto mb-3 animate-spin" size={28} />
        Loading thermal analytics...
      </div>
    );
  }

  if (error) {
    return (
      <div className="rounded-xl border border-red-500/30 bg-red-500/10 p-6 text-red-300">
        <AlertTriangle className="mb-3" size={28} />
        <p className="font-semibold">Analytics API Error</p>
        <p className="mt-2 text-sm">{error}</p>
        <button
          onClick={fetchAnalytics}
          className="mt-4 rounded-lg bg-red-500 px-4 py-2 text-white hover:bg-red-600"
        >
          Retry
        </button>
      </div>
    );
  }

  return (
    <div className="space-y-6 text-white">
      {/* Header */}
      <div className="flex flex-wrap items-center justify-between gap-4">
        <div>
          <h2 className="text-2xl font-bold">Sensor Analytics</h2>
          <p className="mt-1 text-sm text-gray-400">
            Thermal observations and Physics-Informed Neural Network analysis
          </p>
        </div>

        <div className="flex gap-3">
          <button
            onClick={fetchAnalytics}
            className="flex items-center gap-2 rounded-lg border border-white/10 bg-white/5 px-4 py-2 text-sm hover:bg-white/10"
          >
            <RefreshCw size={16} />
            Refresh
          </button>

          <button
            onClick={downloadCSV}
            className="flex items-center gap-2 rounded-lg bg-cyan-500 px-4 py-2 text-sm font-semibold text-black hover:bg-cyan-400"
          >
            <Download size={16} />
            Export CSV
          </button>
        </div>
      </div>

      {/* Metric Cards */}
      <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 xl:grid-cols-4">
        {metricCards.map((card) => {
          const Icon = card.icon;

          return (
            <div
              key={card.title}
              className="rounded-xl border border-white/10 bg-[#111827] p-5"
            >
              <div className="flex items-center justify-between">
                <p className="text-sm text-gray-400">{card.title}</p>
                <Icon className="text-cyan-400" size={21} />
              </div>

              <h3 className="mt-4 text-2xl font-bold">{card.value}</h3>

              <p className="mt-2 text-xs text-gray-500">
                {card.description}
              </p>
            </div>
          );
        })}
      </div>

      {/* Distribution Chart */}
      <div className="rounded-xl border border-white/10 bg-[#111827] p-5">
        <div className="mb-5">
          <h3 className="text-lg font-semibold">
            Temperature Distribution
          </h3>
          <p className="text-sm text-gray-400">
            Synthetic reference observations vs PINN predictions
          </p>
        </div>

        <div className="h-80 w-full">
          <ResponsiveContainer width="100%" height="100%">
            <BarChart data={distribution}>
              <CartesianGrid
                strokeDasharray="3 3"
                stroke="#374151"
              />
              <XAxis
                dataKey="range"
                stroke="#9CA3AF"
                tick={{ fontSize: 11 }}
              />
              <YAxis
                stroke="#9CA3AF"
                tick={{ fontSize: 11 }}
              />
              <Tooltip
                contentStyle={{
                  backgroundColor: "#111827",
                  border: "1px solid #374151",
                  borderRadius: "8px",
                  color: "#fff",
                }}
              />
              <Legend />
              <Bar
                dataKey="actual"
                name="Synthetic Reference"
                fill="#06b6d4"
                radius={[4, 4, 0, 0]}
              />
              <Bar
                dataKey="predicted"
                name="PINN Prediction"
                fill="#a78bfa"
                radius={[4, 4, 0, 0]}
              />
            </BarChart>
          </ResponsiveContainer>
        </div>

        <p className="mt-3 text-xs text-amber-400">
          Note: Predictions outside the 100–500 °C histogram range are not
          included in the displayed bins.
        </p>
      </div>

      {/* Hotspot Table */}
      <div className="overflow-hidden rounded-xl border border-white/10 bg-[#111827]">
        <div className="flex items-center gap-3 border-b border-white/10 p-5">
          <Thermometer className="text-orange-400" size={22} />
          <div>
            <h3 className="font-semibold">Thermal Hotspot Detection</h3>
            <p className="text-sm text-gray-400">
              Highest predicted-temperature locations
            </p>
          </div>
        </div>

        <div className="overflow-x-auto">
          <table className="w-full min-w-[850px] text-left text-sm">
            <thead className="bg-white/5 text-gray-400">
              <tr>
                <th className="px-5 py-4">Location (X, Y, Z)</th>
                <th className="px-5 py-4">Time</th>
                <th className="px-5 py-4">Reference °C</th>
                <th className="px-5 py-4">Predicted °C</th>
                <th className="px-5 py-4">Error °C</th>
              </tr>
            </thead>

            <tbody>
              {hotspots.map((point, index) => (
                <tr
                  key={index}
                  className="border-t border-white/5 hover:bg-white/5"
                >
                  <td className="px-5 py-3 font-mono text-gray-300">
                    ({point.x}, {point.y}, {point.z})
                  </td>
                  <td className="px-5 py-3">{point.time}</td>
                  <td className="px-5 py-3">
                    {point.actual_temperature}
                  </td>
                  <td className="px-5 py-3 font-semibold text-orange-400">
                    {point.predicted_temperature}
                  </td>
                  <td
                    className={`px-5 py-3 font-semibold ${
                      point.prediction_error < 0
                        ? "text-red-400"
                        : "text-green-400"
                    }`}
                  >
                    {point.prediction_error > 0 ? "+" : ""}
                    {point.prediction_error}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>

        {hotspots.length === 0 && (
          <p className="p-6 text-center text-gray-400">
            No thermal hotspots found.
          </p>
        )}
      </div>

      {/* Model Limitation Notice */}
      <div className="rounded-xl border border-amber-500/20 bg-amber-500/5 p-5">
        <div className="flex items-center gap-2 text-amber-400">
          <AlertTriangle size={20} />
          <h3 className="font-semibold">Model Evaluation Note</h3>
        </div>

        <p className="mt-2 text-sm leading-6 text-gray-300">
          These analytics compare PINN predictions against synthetic
          reference data. The displayed metrics use the full synthetic
          dataset, including observations used during training, and should
          not be interpreted as independent validation results. The model
          currently underestimates some high-temperature regions. This
          prototype has not been experimentally validated against real
          turbine measurements.
        </p>
      </div>
    </div>
  );
}