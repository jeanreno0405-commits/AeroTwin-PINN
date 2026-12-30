import { useCallback, useEffect, useState } from "react";
import {
  Database,
  Download,
  RefreshCw,
  Rows3,
  Columns3,
  Thermometer,
  ChevronLeft,
  ChevronRight,
  AlertCircle,
  CheckCircle2,
  LoaderCircle,
} from "lucide-react";

const API_URL = "http://127.0.0.1:8000";

export default function DatasetManager() {
  const [summary, setSummary] = useState(null);
  const [preview, setPreview] = useState(null);
  const [columns, setColumns] = useState([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState("");
  const [offset, setOffset] = useState(0);

  const limit = 10;

  const fetchDataset = useCallback(async () => {
    try {
      setLoading(true);
      setError("");

      const [summaryResponse, previewResponse, columnsResponse] =
        await Promise.all([
          fetch(`${API_URL}/api/datasets/summary`),
          fetch(
            `${API_URL}/api/datasets/preview?limit=${limit}&offset=${offset}`
          ),
          fetch(`${API_URL}/api/datasets/columns`),
        ]);

      if (
        !summaryResponse.ok ||
        !previewResponse.ok ||
        !columnsResponse.ok
      ) {
        throw new Error("Unable to retrieve dataset information.");
      }

      const [summaryData, previewData, columnsData] =
        await Promise.all([
          summaryResponse.json(),
          previewResponse.json(),
          columnsResponse.json(),
        ]);

      setSummary(summaryData);
      setPreview(previewData);
      setColumns(columnsData.columns || []);
    } catch (err) {
      setError(err.message || "Something went wrong.");
    } finally {
      setLoading(false);
    }
  }, [offset]);

  useEffect(() => {
    fetchDataset();
  }, [fetchDataset]);

  const downloadDataset = () => {
    window.location.href = `${API_URL}/api/datasets/export`;
  };

  const formatNumber = (value) => {
    if (value === undefined || value === null) return "—";
    return Number(value).toLocaleString("en-IN", {
      maximumFractionDigits: 2,
    });
  };

  const temperatureStats = summary?.statistics?.Temperature;

  if (loading && !summary) {
    return (
      <div className="flex min-h-[400px] items-center justify-center text-cyan-400">
        <LoaderCircle className="mr-3 animate-spin" size={24} />
        Loading dataset...
      </div>
    );
  }

  if (error && !summary) {
    return (
      <div className="rounded-xl border border-red-500/30 bg-red-500/10 p-6 text-red-300">
        <AlertCircle className="mb-3" size={28} />
        <p className="font-semibold">Dataset loading failed</p>
        <p className="mt-2 text-sm">{error}</p>
        <button
          onClick={fetchDataset}
          className="mt-4 rounded-lg bg-red-500/20 px-4 py-2 text-sm"
        >
          Try Again
        </button>
      </div>
    );
  }

  return (
    <div className="space-y-6 text-slate-100">

      {/* Header */}
      <div className="flex flex-col justify-between gap-4 md:flex-row md:items-center">
        <div>
          <div className="flex items-center gap-3">
            <Database className="text-cyan-400" size={30} />
            <h1 className="text-2xl font-bold">Dataset Management</h1>
          </div>

          <p className="mt-2 text-sm text-slate-400">
            Explore, inspect and export the AeroTwin thermal dataset.
          </p>
        </div>

        <div className="flex gap-3">
          <button
            onClick={fetchDataset}
            className="flex items-center gap-2 rounded-lg border border-slate-700 px-4 py-2 text-sm hover:bg-slate-800"
          >
            <RefreshCw size={16} />
            Refresh
          </button>

          <button
            onClick={downloadDataset}
            className="flex items-center gap-2 rounded-lg bg-cyan-500 px-4 py-2 text-sm font-semibold text-slate-950 hover:bg-cyan-400"
          >
            <Download size={16} />
            Download CSV
          </button>
        </div>
      </div>

      {error && (
        <div className="rounded-lg border border-amber-500/30 bg-amber-500/10 p-3 text-sm text-amber-300">
          {error}
        </div>
      )}

      {/* Dataset information */}
      <div className="rounded-xl border border-slate-700 bg-slate-900 p-5">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div>
            <p className="text-sm text-slate-400">Dataset file</p>
            <h2 className="mt-1 text-lg font-semibold">
              {summary?.dataset_name}
            </h2>
          </div>

          <div className="flex items-center gap-2 rounded-full bg-emerald-500/10 px-3 py-1 text-sm text-emerald-400">
            <CheckCircle2 size={16} />
            Connected
          </div>
        </div>

        <p className="mt-3 text-sm text-slate-400">
          Source: {summary?.data_source}
        </p>
      </div>

      {/* Statistics cards */}
      <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 xl:grid-cols-4">

        <StatCard
          icon={<Rows3 size={22} />}
          label="Total Records"
          value={formatNumber(summary?.total_rows)}
        />

        <StatCard
          icon={<Columns3 size={22} />}
          label="Total Columns"
          value={formatNumber(summary?.total_columns)}
        />

        <StatCard
          icon={<AlertCircle size={22} />}
          label="Missing Values"
          value={formatNumber(summary?.missing_values)}
        />

        <StatCard
          icon={<Thermometer size={22} />}
          label="Average Temperature"
          value={`${formatNumber(temperatureStats?.mean)} °C`}
        />
      </div>

      {/* Temperature statistics */}
      <div className="rounded-xl border border-slate-700 bg-slate-900 p-5">
        <h2 className="mb-5 text-lg font-semibold">
          Temperature Statistics
        </h2>

        <div className="grid grid-cols-1 gap-5 sm:grid-cols-3">
          <TemperatureStat
            label="Minimum Temperature"
            value={temperatureStats?.minimum}
          />

          <TemperatureStat
            label="Maximum Temperature"
            value={temperatureStats?.maximum}
          />

          <TemperatureStat
            label="Median Temperature"
            value={temperatureStats?.median}
          />
        </div>
      </div>

      {/* Dataset preview */}
      <div className="overflow-hidden rounded-xl border border-slate-700 bg-slate-900">

        <div className="flex flex-wrap items-center justify-between gap-3 border-b border-slate-700 p-5">
          <div>
            <h2 className="text-lg font-semibold">Dataset Preview</h2>
            <p className="mt-1 text-sm text-slate-400">
              Inspect individual synthetic thermal observations.
            </p>
          </div>

          <span className="text-sm text-slate-400">
            Showing {preview?.returned_records || 0} of{" "}
            {formatNumber(preview?.total_records)} records
          </span>
        </div>

        <div className="overflow-x-auto">
          <table className="w-full min-w-[700px] text-left text-sm">
            <thead className="bg-slate-800 text-slate-300">
              <tr>
                <th className="px-5 py-4">#</th>
                {preview?.columns?.map((column) => (
                  <th key={column} className="px-5 py-4">
                    {column}
                    {column === "Temperature" ? " (°C)" : ""}
                  </th>
                ))}
              </tr>
            </thead>

            <tbody>
              {preview?.records?.map((record, index) => (
                <tr
                  key={`${offset}-${index}`}
                  className="border-t border-slate-800 hover:bg-slate-800/60"
                >
                  <td className="px-5 py-3 text-slate-500">
                    {offset + index + 1}
                  </td>

                  {preview.columns.map((column) => (
                    <td key={column} className="px-5 py-3">
                      {formatNumber(record[column])}
                    </td>
                  ))}
                </tr>
              ))}

              {(!preview?.records || preview.records.length === 0) && (
                <tr>
                  <td
                    colSpan={(preview?.columns?.length || 0) + 1}
                    className="px-5 py-8 text-center text-slate-400"
                  >
                    No records available.
                  </td>
                </tr>
              )}
            </tbody>
          </table>
        </div>

        {/* Pagination */}
        <div className="flex items-center justify-between border-t border-slate-700 p-4">
          <button
            disabled={offset === 0 || loading}
            onClick={() => setOffset(Math.max(0, offset - limit))}
            className="flex items-center gap-2 rounded-lg border border-slate-700 px-3 py-2 text-sm disabled:cursor-not-allowed disabled:opacity-30 hover:bg-slate-800"
          >
            <ChevronLeft size={16} />
            Previous
          </button>

          <span className="text-sm text-slate-400">
            Page {Math.floor(offset / limit) + 1} of{" "}
            {Math.max(1, Math.ceil((summary?.total_rows || 0) / limit))}
          </span>

          <button
            disabled={
              offset + limit >= (summary?.total_rows || 0) || loading
            }
            onClick={() => setOffset(offset + limit)}
            className="flex items-center gap-2 rounded-lg border border-slate-700 px-3 py-2 text-sm disabled:cursor-not-allowed disabled:opacity-30 hover:bg-slate-800"
          >
            Next
            <ChevronRight size={16} />
          </button>
        </div>
      </div>

      {/* Column information */}
      <div className="overflow-hidden rounded-xl border border-slate-700 bg-slate-900">
        <div className="border-b border-slate-700 p-5">
          <h2 className="text-lg font-semibold">Column Information</h2>
          <p className="mt-1 text-sm text-slate-400">
            Data types and quality information for each feature.
          </p>
        </div>

        <div className="overflow-x-auto">
          <table className="w-full min-w-[600px] text-left text-sm">
            <thead className="bg-slate-800 text-slate-300">
              <tr>
                <th className="px-5 py-4">Column Name</th>
                <th className="px-5 py-4">Data Type</th>
                <th className="px-5 py-4">Missing Values</th>
                <th className="px-5 py-4">Unique Values</th>
              </tr>
            </thead>

            <tbody>
              {columns.map((column) => (
                <tr
                  key={column.name}
                  className="border-t border-slate-800"
                >
                  <td className="px-5 py-4 font-medium">
                    {column.name}
                  </td>
                  <td className="px-5 py-4 text-cyan-300">
                    {column.data_type}
                  </td>
                  <td className="px-5 py-4">
                    {column.missing_values}
                  </td>
                  <td className="px-5 py-4">
                    {formatNumber(column.unique_values)}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>

      <p className="text-xs text-slate-500">
        Note: This is a synthetic thermal dataset generated for the
        AeroTwin PINN prototype. Values are simulated and are not
        experimental turbine measurements.
      </p>
    </div>
  );
}

function StatCard({ icon, label, value }) {
  return (
    <div className="rounded-xl border border-slate-700 bg-slate-900 p-5">
      <div className="mb-4 flex items-center justify-between">
        <p className="text-sm text-slate-400">{label}</p>
        <span className="text-cyan-400">{icon}</span>
      </div>

      <p className="text-2xl font-bold">{value}</p>
    </div>
  );
}

function TemperatureStat({ label, value }) {
  return (
    <div className="rounded-lg bg-slate-800/70 p-4">
      <p className="text-sm text-slate-400">{label}</p>
      <p className="mt-2 text-xl font-semibold text-cyan-300">
        {value === undefined ? "—" : `${Number(value).toFixed(2)} °C`}
      </p>
    </div>
  );
}