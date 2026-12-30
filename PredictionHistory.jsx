import { useEffect, useState } from "react";
import {
  Activity,
  AlertCircle,
  Download,
  RefreshCw,
  Database,
  Thermometer,
  Search,
} from "lucide-react";

const API = "http://127.0.0.1:8000/api/analytics";

export default function PredictionHistory() {
  const [records, setRecords] = useState([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState("");
  const [search, setSearch] = useState("");

  const loadHistory = async () => {
    setLoading(true);
    setError("");

    try {
      const response = await fetch(`${API}/history?limit=100`);

      if (!response.ok) {
        throw new Error("Unable to load prediction history.");
      }

      const data = await response.json();

      setRecords(
        Array.isArray(data) ? data : data.records || []
      );
    } catch (err) {
      setError(err.message || "Could not connect to the AeroTwin API.");
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    loadHistory();
  }, []);

  const filteredRecords = records.filter((record) =>
    Object.values(record).some((value) =>
      String(value).toLowerCase().includes(search.toLowerCase())
    )
  );

  const exportCSV = () => {
    window.location.href = `${API}/export`;
  };

  const getValue = (record, keys) => {
    for (const key of keys) {
      if (record[key] !== undefined && record[key] !== null) {
        return record[key];
      }
    }

    return "N/A";
  };

  const formatValue = (value) => {
    const number = Number(value);

    return Number.isFinite(number) ? number.toFixed(2) : value;
  };

  return (
    <div className="space-y-6 text-white">
      {/* Header */}
      <div className="flex flex-wrap items-center justify-between gap-4">
        <div>
          <h1 className="text-2xl font-bold">Prediction History</h1>
          <p className="mt-1 text-sm text-gray-400">
            Explore historical thermal observations and PINN predictions.
          </p>
        </div>

        <div className="flex flex-wrap gap-2">
          <button
            onClick={loadHistory}
            disabled={loading}
            className="flex items-center gap-2 rounded-lg border border-white/10 bg-white/5 px-4 py-2 text-sm hover:bg-white/10 disabled:opacity-50"
          >
            <RefreshCw
              size={16}
              className={loading ? "animate-spin" : ""}
            />
            Refresh
          </button>

          <button
            onClick={exportCSV}
            className="flex items-center gap-2 rounded-lg bg-cyan-600 px-4 py-2 text-sm font-medium text-white hover:bg-cyan-500"
          >
            <Download size={16} />
            Export CSV
          </button>
        </div>
      </div>

      {/* Summary Cards */}
      <div className="grid grid-cols-1 gap-4 sm:grid-cols-3">
        <SummaryCard
          icon={Database}
          title="Records Loaded"
          value={records.length.toLocaleString()}
        />

        <SummaryCard
          icon={Activity}
          title="Displayed Records"
          value={filteredRecords.length.toLocaleString()}
        />

        <SummaryCard
          icon={Thermometer}
          title="Record Source"
          value="AeroTwin API"
        />
      </div>

      {/* Search */}
      <div className="flex items-center gap-3 rounded-xl border border-white/10 bg-white/5 px-4 py-3">
        <Search size={18} className="text-gray-400" />

        <input
          type="text"
          placeholder="Search coordinates, temperature or values..."
          value={search}
          onChange={(event) => setSearch(event.target.value)}
          className="w-full bg-transparent text-sm text-white outline-none placeholder:text-gray-500"
        />
      </div>

      {/* Loading */}
      {loading && (
        <div className="rounded-xl border border-white/10 bg-white/5 p-8 text-center text-gray-400">
          Loading prediction history...
        </div>
      )}

      {/* Error */}
      {!loading && error && (
        <div className="flex items-center gap-3 rounded-xl border border-red-500/30 bg-red-500/10 p-5 text-red-300">
          <AlertCircle size={22} />

          <div>
            <p className="font-semibold">Unable to load history</p>
            <p className="mt-1 text-sm">{error}</p>

            <button
              onClick={loadHistory}
              className="mt-3 text-sm underline"
            >
              Try again
            </button>
          </div>
        </div>
      )}

      {/* History Table */}
      {!loading && !error && (
        <div className="overflow-hidden rounded-xl border border-white/10 bg-white/5">
          <div className="flex flex-wrap items-center justify-between gap-3 border-b border-white/10 p-5">
            <div>
              <h2 className="font-semibold">Thermal Prediction Records</h2>

              <p className="mt-1 text-xs text-gray-500">
                Maximum 100 records per request
              </p>
            </div>

            <span className="rounded-full bg-cyan-500/10 px-3 py-1 text-xs text-cyan-300">
              API Data
            </span>
          </div>

          {filteredRecords.length === 0 ? (
            <div className="p-10 text-center text-gray-400">
              No prediction records found.
            </div>
          ) : (
            <div className="overflow-x-auto">
              <table className="w-full min-w-[900px] text-left text-sm">
                <thead className="bg-black/20 text-xs uppercase text-gray-400">
                  <tr>
                    <th className="px-4 py-4">#</th>
                    <th className="px-4 py-4">X</th>
                    <th className="px-4 py-4">Y</th>
                    <th className="px-4 py-4">Z</th>
                    <th className="px-4 py-4">Time</th>
                    <th className="px-4 py-4">Actual °C</th>
                    <th className="px-4 py-4">Predicted °C</th>
                    <th className="px-4 py-4">Error °C</th>
                  </tr>
                </thead>

                <tbody>
                  {filteredRecords.map((record, index) => {
                    const actual = getValue(record, [
                      "Temperature",
                      "actual_temperature",
                      "actual",
                    ]);

                    const predicted = getValue(record, [
                      "Predicted_Temperature",
                      "predicted_temperature",
                      "predicted",
                    ]);

                    const errorValue = getValue(record, [
                      "Error",
                      "error",
                      "prediction_error",
                    ]);

                    return (
                      <tr
                        key={index}
                        className="border-t border-white/5 hover:bg-white/5"
                      >
                        <td className="px-4 py-3 text-gray-500">
                          {index + 1}
                        </td>

                        <td className="px-4 py-3">
                          {formatValue(getValue(record, ["X", "x"]))}
                        </td>

                        <td className="px-4 py-3">
                          {formatValue(getValue(record, ["Y", "y"]))}
                        </td>

                        <td className="px-4 py-3">
                          {formatValue(getValue(record, ["Z", "z"]))}
                        </td>

                        <td className="px-4 py-3">
                          {formatValue(getValue(record, ["Time", "time"]))}
                        </td>

                        <td className="px-4 py-3 text-cyan-300">
                          {formatValue(actual)}
                        </td>

                        <td className="px-4 py-3 text-green-300">
                          {formatValue(predicted)}
                        </td>

                        <td className="px-4 py-3 text-yellow-300">
                          {formatValue(errorValue)}
                        </td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
          )}
        </div>
      )}

      {/* Information */}
      <div className="rounded-xl border border-yellow-500/20 bg-yellow-500/5 p-4">
        <p className="text-sm leading-6 text-gray-400">
          <span className="font-semibold text-yellow-300">
            Data transparency:
          </span>{" "}
          These records represent synthetic thermal observations and
          corresponding PINN predictions. They are not real turbine sensor
          measurements or experimentally validated results.
        </p>
      </div>
    </div>
  );
}

function SummaryCard({ icon: Icon, title, value }) {
  return (
    <div className="rounded-xl border border-white/10 bg-white/5 p-5">
      <div className="mb-3 flex items-center justify-between">
        <p className="text-sm text-gray-400">{title}</p>
        <Icon size={20} className="text-cyan-400" />
      </div>

      <h3 className="text-2xl font-bold">{value}</h3>
    </div>
  );
}