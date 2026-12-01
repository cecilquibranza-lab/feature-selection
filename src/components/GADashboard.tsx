"use client"

import { useCallback, useEffect, useRef, useState } from "react"
import Image from "next/image"
import DatasetExplorer from "@/components/DatasetExplorer"

type Algorithm = "simple" | "cg-ga"
type Status = "idle" | "running" | "paused" | "finished" | "stopped" | "disconnected"
type Metric = "frequency" | "relevance" | "redundancy" | "probability"

type MutationEvent = {
  feature_index: number
  from: number
  to: number
  type: "random" | "guided"
  operation?: "add" | "remove"
  raw_weight: number
  probability: number
}

type HistoryPoint = {
  requests: number
  best_fitness: number
  selected_count: number
  diversity: number
}

type AlgorithmState = {
  algorithm: Algorithm
  generation: number
  requests: number
  unique_evaluations: number
  cache_hits: number
  best_chromosome: number[]
  current_offspring: number[]
  best_fitness: number
  current_fitness: number
  mean_fitness: number
  selected_count: number
  current_cv_rmse: number | null
  population: number[][]
  population_fitnesses: Array<number | null>
  selection_frequencies: number[]
  relevance: number[]
  redundancy: number[]
  addition_weights: number[]
  removal_weights: number[]
  mutation_probabilities: number[]
  population_diversity: number
  mutation_event: MutationEvent | null
  elapsed_seconds: number
  status: Status
  history: HistoryPoint[]
  history_point?: HistoryPoint
  test_rmse?: number
  runtime_seconds?: number
  seed_count?: number
  seed_values?: number[]
  seed_results?: Array<Record<string, number>>
}

type Settings = {
  population_size: number
  budget: number
  feature_penalty: number
  seed: number
  seed_count: number
  threshold: number
  tournament_size: number
  crossover_probability: number
  mutation_probability: number
}

const API_URL = process.env.NEXT_PUBLIC_GA_API_URL || "http://localhost:8000"
const ALGORITHMS: Algorithm[] = ["simple", "cg-ga"]
const EMPTY = Array.from({ length: 50 }, () => 0)
const DEFAULT_SETTINGS: Settings = {
  population_size: 40,
  budget: 2000,
  feature_penalty: 0.1,
  seed: 100,
  seed_count: 10,
  threshold: 1.05,
  tournament_size: 3,
  crossover_probability: 0.9,
  mutation_probability: 0.8,
}

function emptyState(algorithm: Algorithm): AlgorithmState {
  return {
    algorithm,
    generation: 0,
    requests: 0,
    unique_evaluations: 0,
    cache_hits: 0,
    best_chromosome: EMPTY,
    current_offspring: EMPTY,
    best_fitness: Number.NaN,
    current_fitness: Number.NaN,
    mean_fitness: Number.NaN,
    selected_count: 0,
    current_cv_rmse: null,
    population: [],
    population_fitnesses: [],
    selection_frequencies: EMPTY,
    relevance: EMPTY,
    redundancy: EMPTY,
    addition_weights: EMPTY,
    removal_weights: EMPTY,
    mutation_probabilities: EMPTY,
    population_diversity: 0,
    mutation_event: null,
    elapsed_seconds: 0,
    status: "idle",
    history: [],
  }
}

function fmt(value: number | null | undefined, digits = 4) {
  return value == null || !Number.isFinite(value) ? "—" : value.toFixed(digits)
}

function algorithmName(algorithm: Algorithm) {
  return algorithm === "simple" ? "Simple GA" : "CG-GA"
}

function linePath(
  points: HistoryPoint[],
  key: "best_fitness" | "selected_count" | "diversity",
  width: number,
  height: number,
  maxX: number,
  minY: number,
  maxY: number,
) {
  if (!points.length) return ""
  return points
    .map((point, index) => {
      const x = 44 + (point.requests / Math.max(1, maxX)) * (width - 60)
      const value = point[key]
      const y =
        12 +
        ((maxY - value) / Math.max(0.000001, maxY - minY)) * (height - 38)
      return `${index ? "L" : "M"}${x.toFixed(1)},${y.toFixed(1)}`
    })
    .join(" ")
}

function Chart({
  title,
  states,
  metric,
  height = 190,
  threshold,
}: {
  title: string
  states: Record<Algorithm, AlgorithmState>
  metric: "best_fitness" | "selected_count" | "diversity"
  height?: number
  threshold?: number
}) {
  const width = 1000
  const all = ALGORITHMS.flatMap((algorithm) => states[algorithm].history)
  const values = all.map((point) => point[metric])
  const maxX = Math.max(1, ...all.map((point) => point.requests))
  let minY = values.length ? Math.min(...values) : metric === "best_fitness" ? 1 : 0
  let maxY = values.length ? Math.max(...values) : metric === "diversity" ? 0.5 : 1.1
  if (threshold != null) {
    minY = Math.min(minY, threshold)
    maxY = Math.max(maxY, threshold)
  }
  const padding = Math.max((maxY - minY) * 0.12, 0.01)
  minY -= padding
  maxY += padding
  const thresholdY =
    threshold == null
      ? null
      : 12 +
        ((maxY - threshold) / Math.max(0.000001, maxY - minY)) * (height - 38)

  return (
    <section className="panel overflow-hidden">
      <div className="section-heading">
        <div>
          <p className="eyebrow">Live telemetry</p>
          <h3>{title}</h3>
        </div>
        <div className="chart-legend">
          <span><i className="legend-line simple" />Simple GA</span>
          <span><i className="legend-line cg" />CG-GA</span>
        </div>
      </div>
      <div className="px-3 pb-3">
        <svg
          aria-label={title}
          className="h-auto w-full"
          viewBox={`0 0 ${width} ${height}`}
          role="img"
        >
          {[0, 0.25, 0.5, 0.75, 1].map((fraction) => {
            const y = 12 + fraction * (height - 38)
            const value = maxY - fraction * (maxY - minY)
            return (
              <g key={fraction}>
                <line className="chart-grid" x1="44" x2={width - 16} y1={y} y2={y} />
                <text className="chart-label" x="38" y={y + 4} textAnchor="end">
                  {metric === "selected_count" ? value.toFixed(0) : value.toFixed(2)}
                </text>
              </g>
            )
          })}
          {thresholdY != null && (
            <g>
              <line
                className="threshold-line"
                x1="44"
                x2={width - 16}
                y1={thresholdY}
                y2={thresholdY}
              />
              <text className="threshold-label" x={width - 18} y={thresholdY - 5} textAnchor="end">
                J = {threshold?.toFixed(2)}
              </text>
            </g>
          )}
          <path
            className="series-simple"
            d={linePath(states.simple.history, metric, width, height, maxX, minY, maxY)}
          />
          <path
            className="series-cg"
            d={linePath(states["cg-ga"].history, metric, width, height, maxX, minY, maxY)}
          />
          <line className="chart-axis" x1="44" x2={width - 16} y1={height - 26} y2={height - 26} />
          <text className="chart-label" x={width / 2} y={height - 5} textAnchor="middle">
            Cumulative candidate evaluation requests
          </text>
        </svg>
      </div>
    </section>
  )
}

type StatTrend = "up" | "down" | "unchanged"
type StatTone = "good" | "bad" | "neutral"

function Stat({
  label,
  value,
  numericValue,
  updateKey,
  lowerIsBetter = false,
}: {
  label: string
  value: string
  numericValue: number | null
  updateKey: object
  lowerIsBetter?: boolean
}) {
  const currentValue =
    typeof numericValue === "number" && Number.isFinite(numericValue)
      ? numericValue
      : null
  const previousValue = useRef(currentValue)
  const lastFlashAt = useRef(Number.NEGATIVE_INFINITY)
  const [trend, setTrend] = useState<StatTrend>("unchanged")
  const [tone, setTone] = useState<StatTone>("neutral")
  const [flashKey, setFlashKey] = useState(0)

  useEffect(() => {
    const previous = previousValue.current
    previousValue.current = currentValue
    if (previous === currentValue) {
      setTrend("unchanged")
      setTone("neutral")
      return
    }

    if (previous === null || currentValue === null) {
      setTrend("unchanged")
      setTone("neutral")
    } else {
      const direction = currentValue > previous ? "up" : "down"
      const improved = lowerIsBetter ? direction === "down" : direction === "up"
      setTrend(direction)
      setTone(lowerIsBetter ? (improved ? "good" : "bad") : "neutral")
    }

    const now = performance.now()
    if (now - lastFlashAt.current >= 500) {
      lastFlashAt.current = now
      setFlashKey((key) => key + 1)
    }
  }, [currentValue, lowerIsBetter, updateKey])

  const indicator =
    trend === "up" ? "↑" : trend === "down" ? "↓" : "—"
  const trendDescription =
    trend === "unchanged"
      ? "Unchanged"
      : `${trend === "up" ? "Increased" : "Decreased"}; ${
          tone === "neutral" ? "neutral change" : tone === "good" ? "improvement" : "deterioration"
        }`

  return (
    <div
      key={flashKey}
      className={`stat${flashKey > 0 ? " stat-flash" : ""}`}
    >
      <span>{label}</span>
      <strong className="stat-value-row">
        <span className="stat-number">{value}</span>
        <span
          aria-label={trendDescription}
          className={`stat-trend trend-${tone}`}
          title={trendDescription}
        >
          {indicator}
        </span>
      </strong>
    </div>
  )
}

function ParameterHelp({
  label,
  description,
}: {
  label: string
  description: string
}) {
  const [visible, setVisible] = useState(false)
  const timer = useRef<ReturnType<typeof setTimeout> | null>(null)
  const tooltipId = `parameter-help-${label.toLowerCase().replace(/[^a-z0-9]+/g, "-")}`

  const cancelTimer = () => {
    if (timer.current) clearTimeout(timer.current)
    timer.current = null
  }
  const scheduleTooltip = () => {
    cancelTimer()
    timer.current = setTimeout(() => setVisible(true), 2000)
  }
  const hideTooltip = () => {
    cancelTimer()
    setVisible(false)
  }

  useEffect(() => cancelTimer, [])

  return (
    <span
      className="parameter-help"
      onBlurCapture={hideTooltip}
      onFocusCapture={scheduleTooltip}
      onPointerEnter={scheduleTooltip}
      onPointerLeave={hideTooltip}
    >
      <button
        aria-describedby={visible ? tooltipId : undefined}
        aria-expanded={visible}
        aria-label={`Help for ${label}`}
        className="parameter-help-button"
        onClick={() => setVisible((current) => !current)}
        type="button"
      >
        ?
      </button>
      {visible && (
        <span className="parameter-tooltip" id={tooltipId} role="tooltip">
          {description}
        </span>
      )}
    </span>
  )
}

function AlgorithmPanel({
  state,
  metric,
  onMetric,
  selectedFeature,
  onSelectFeature,
}: {
  state: AlgorithmState
  metric: Metric
  onMetric: (metric: Metric) => void
  selectedFeature: number
  onSelectFeature: (feature: number) => void
}) {
  const values =
    metric === "frequency"
      ? state.selection_frequencies
      : metric === "relevance"
        ? state.relevance
        : metric === "redundancy"
          ? state.redundancy
          : state.algorithm === "simple"
            ? Array.from({ length: 50 }, () => 1 / 50)
            : state.mutation_probabilities
  const mutationIndex = state.mutation_event?.feature_index

  return (
    <section className={`algorithm-panel ${state.algorithm === "cg-ga" ? "cg-panel" : ""}`}>
      <div className="algorithm-header">
        <div>
          <p className="eyebrow">
            {state.algorithm === "simple" ? "Baseline" : "Correlation guided"}
            {state.seed_count ? ` · average of ${state.seed_count} seeds` : ""}
          </p>
          <h2>{algorithmName(state.algorithm)}</h2>
        </div>
        <span className={`status-pill status-${state.status}`}>
          <i />
          {state.status}
        </span>
      </div>
      <div className="stat-grid">
        <Stat
          label="Generation"
          numericValue={state.generation}
          updateKey={state}
          value={String(state.generation)}
        />
        <Stat
          label="Evaluation requests"
          numericValue={state.requests}
          updateKey={state}
          value={state.requests.toLocaleString()}
        />
        <Stat
          label="Best fitness J"
          lowerIsBetter
          numericValue={state.best_fitness}
          updateKey={state}
          value={fmt(state.best_fitness)}
        />
        <Stat
          label="Population mean fitness"
          lowerIsBetter
          numericValue={state.mean_fitness}
          updateKey={state}
          value={fmt(state.mean_fitness)}
        />
        <Stat
          label={state.seed_count && state.seed_count > 1 ? "Selected features (avg.)" : "Selected features"}
          numericValue={state.selected_count}
          updateKey={state}
          value={
            state.seed_count && state.seed_count > 1
              ? fmt(state.selected_count, 1)
              : String(state.selected_count)
          }
        />
        <Stat
          label="Diversity"
          numericValue={state.population_diversity}
          updateKey={state}
          value={fmt(state.population_diversity, 3)}
        />
        <Stat
          label="CV RMSE"
          lowerIsBetter
          numericValue={state.current_cv_rmse}
          updateKey={state}
          value={fmt(state.current_cv_rmse, 3)}
        />
        <Stat
          label="Cache hits"
          numericValue={state.cache_hits}
          updateKey={state}
          value={state.cache_hits.toLocaleString()}
        />
      </div>
      <div className="feature-toolbar">
        <div>
          <p className="eyebrow">Best chromosome outline</p>
          <h3>Feature matrix</h3>
        </div>
        <p className="feature-key">
          <span>{state.seed_count && state.seed_count > 1 ? "Fill: best-mask selection frequency across seeds" : "Fill: selected in best mask"}</span>
          <span>Corner: offspring differs</span>
        </p>
        <label>
          <span className="sr-only">Feature tile metric</span>
          <select value={metric} onChange={(event) => onMetric(event.target.value as Metric)}>
            <option value="frequency">Population selection frequency</option>
            <option value="relevance">Absolute Pearson relevance</option>
            <option value="redundancy">Feature redundancy</option>
            <option value="probability">Mutation selection probability</option>
          </select>
        </label>
      </div>
      <div className="feature-grid">
        {values.map((value, index) => {
          const selectionFrequency = state.best_chromosome[index]
          const selected = selectionFrequency >= 0.5
          const mutation =
            mutationIndex === index
              ? state.mutation_event?.type === "guided"
                ? "mutation-guided"
                : "mutation-random"
              : ""
          return (
            <button
              aria-label={`Inspect feature ${index + 1}`}
              className={`feature-tile ${selected ? "selected" : ""} ${selectedFeature === index ? "inspecting" : ""} ${mutation} ${mutationIndex === index ? (state.mutation_event?.to === 1 ? "bit-added" : "bit-removed") : ""} ${state.current_offspring[index] !== state.best_chromosome[index] ? "offspring-diff" : ""}`}
              key={index}
              onClick={() => onSelectFeature(index)}
              style={{
                backgroundColor:
                  selectionFrequency > 0
                    ? `rgba(63, 185, 80, ${0.08 + selectionFrequency * 0.25})`
                    : undefined,
              }}
              title={`Selected in ${(selectionFrequency * 100).toFixed(1)}% of seed best masks`}
              type="button"
            >
              <span>F{String(index + 1).padStart(2, "0")}</span>
              <strong>{Math.round(value * 100)}%</strong>
              <i>
                <b style={{ width: `${Math.max(0, Math.min(100, value * 100))}%` }} />
              </i>
            </button>
          )
        })}
      </div>
    </section>
  )
}

function FeatureInspector({
  feature,
  state,
}: {
  feature: number
  state: AlgorithmState
}) {
  const selected = state.best_chromosome[feature] >= 0.5
  const event =
    state.mutation_event?.feature_index === feature ? state.mutation_event : null
  const weight = selected
    ? state.removal_weights[feature]
    : state.addition_weights[feature]
  return (
    <aside className="panel inspector">
      <div className="section-heading">
        <div>
          <p className="eyebrow">{algorithmName(state.algorithm)}</p>
          <h3>Feature inspector</h3>
        </div>
        <span className="feature-id">F{String(feature + 1).padStart(2, "0")}</span>
      </div>
      <dl>
        <div><dt>Name</dt><dd>Feature{feature + 1}</dd></div>
        <div><dt>Binary state</dt><dd className={selected ? "positive" : ""}>{selected ? "1 · Selected" : "0 · Excluded"}</dd></div>
        <div><dt>Absolute Pearson relevance</dt><dd>{fmt(state.relevance[feature], 5)}</dd></div>
        <div><dt>Current redundancy</dt><dd>{fmt(state.redundancy[feature], 5)}</dd></div>
        <div><dt>Population frequency</dt><dd>{fmt(state.selection_frequencies[feature] * 100, 1)}%</dd></div>
        <div><dt>{selected ? "Removal" : "Addition"} raw weight</dt><dd>{state.algorithm === "simple" ? "Uniform" : fmt(weight, 6)}</dd></div>
        <div><dt>Normalized mutation probability</dt><dd>{state.algorithm === "simple" ? "0.020000" : fmt(state.mutation_probabilities[feature], 6)}</dd></div>
        <div><dt>Most recent mutation</dt><dd>{event ? `${event.type} · ${event.from}→${event.to}` : "None for this feature"}</dd></div>
      </dl>
      <div className="formula">
        {state.algorithm === "cg-ga" ? (
          <>
            <strong>Source formulas</strong>
            <code>add = (0.05 + relevance) × (1 − 0.7 × redundancy)</code>
            <code>remove = (0.05 + 1 − relevance) × (1 + redundancy)</code>
            <p>Probabilities are each eligible feature’s raw weight divided by the eligible weight sum.</p>
          </>
        ) : (
          <p>Simple GA chooses one of 50 positions uniformly for each random one-bit mutation. Empty masks are repaired exactly as in the supplied implementation.</p>
        )}
      </div>
    </aside>
  )
}

function PopulationHeatmap({ states }: { states: Record<Algorithm, AlgorithmState> }) {
  return (
    <details className="panel heatmap-panel">
      <summary>
        <span>
          <span className="eyebrow">Optional detail</span>
          Population heatmap
        </span>
        <small>{Math.max(...ALGORITHMS.map((algorithm) => states[algorithm].population.length), 0) || 40} chromosomes × 50 features · color intensity averages across seeds</small>
      </summary>
      <div className="heatmap-wrap">
        {ALGORITHMS.map((algorithm) => (
          <div key={algorithm}>
            <h4>{algorithmName(algorithm)}</h4>
            <div className="heatmap">
              {states[algorithm].population.flatMap((row, rowIndex) =>
                row.map((bit, columnIndex) => (
                  <i
                    className={bit >= 0.5 ? "on" : ""}
                    style={{
                      backgroundColor: bit > 0
                        ? `rgba(63, 185, 80, ${0.12 + bit * 0.78})`
                        : undefined,
                    }}
                    key={`${rowIndex}-${columnIndex}`}
                    title={`Chromosome slot ${rowIndex + 1}, F${columnIndex + 1}: selected in ${(bit * 100).toFixed(1)}% of seeds`}
                  />
                )),
              )}
            </div>
          </div>
        ))}
      </div>
    </details>
  )
}

export default function GADashboard() {
  const [connected, setConnected] = useState(false)
  const [activeTab, setActiveTab] = useState<"simulation" | "dataset">("simulation")
  const [connectionText, setConnectionText] = useState("Checking backend")
  const [experimentId, setExperimentId] = useState<string | null>(null)
  const [states, setStates] = useState<Record<Algorithm, AlgorithmState>>({
    simple: emptyState("simple"),
    "cg-ga": emptyState("cg-ga"),
  })
  const [metric, setMetric] = useState<Record<Algorithm, Metric>>({
    simple: "frequency",
    "cg-ga": "frequency",
  })
  const [selectedFeature, setSelectedFeature] = useState(14)
  const [inspectorAlgorithm, setInspectorAlgorithm] = useState<Algorithm>("cg-ga")
  const [settings, setSettings] = useState(DEFAULT_SETTINGS)
  const [settingsOpen, setSettingsOpen] = useState(false)
  const [speed, setSpeed] = useState("1")
  const queueRef = useRef<AlgorithmState[]>([])
  const resultRef = useRef<Partial<Record<Algorithm, AlgorithmState>>>({})
  const sourceRef = useRef<EventSource | null>(null)

  const checkHealth = useCallback(async () => {
    try {
      const response = await fetch(`${API_URL}/health`, { cache: "no-store" })
      if (!response.ok) throw new Error("Backend unavailable")
      const health = await response.json()
      setConnected(true)
      setConnectionText(`Connected · ${health.development_rows + health.test_rows} rows`)
    } catch {
      setConnected(false)
      setConnectionText("Backend disconnected")
      setStates((current) => ({
        simple: { ...current.simple, status: "disconnected" },
        "cg-ga": { ...current["cg-ga"], status: "disconnected" },
      }))
    }
  }, [])

  useEffect(() => {
    checkHealth()
    const interval = window.setInterval(checkHealth, 10000)
    return () => window.clearInterval(interval)
  }, [checkHealth])

  useEffect(() => {
    const delay = speed === "max" ? 16 : 180 / Number(speed)
    const interval = window.setInterval(() => {
      const batchSize = speed === "max" ? queueRef.current.length : 1
      for (let count = 0; count < batchSize; count += 1) {
        const next = queueRef.current.shift()
        if (!next) break
        setStates((current) => {
          const previous = current[next.algorithm]
          return {
            ...current,
            [next.algorithm]: {
              ...next,
              history: next.history_point
                ? [...previous.history, next.history_point]
                : previous.history,
            },
          }
        })
      }
      if (queueRef.current.length === 0 && Object.keys(resultRef.current).length) {
        setStates((current) => {
          const updated = { ...current }
          for (const algorithm of ALGORITHMS) {
            const result = resultRef.current[algorithm]
            if (result) {
              updated[algorithm] = {
                ...current[algorithm],
                ...result,
                history: current[algorithm].history,
              }
            }
          }
          resultRef.current = {}
          return updated
        })
      }
    }, delay)
    return () => window.clearInterval(interval)
  }, [speed])

  const begin = async (algorithms: Algorithm[]) => {
    if (!connected) return
    if (experimentId) {
      await fetch(`${API_URL}/experiments/${experimentId}/stop`, {
        method: "POST",
      })
    }
    sourceRef.current?.close()
    queueRef.current = []
    resultRef.current = {}
    setStates((current) => {
      const updated = { ...current }
      for (const algorithm of algorithms) {
        updated[algorithm] = { ...emptyState(algorithm), status: "running" }
      }
      return updated
    })
    const response = await fetch(`${API_URL}/experiments`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ algorithms, config: settings }),
    })
    if (!response.ok) {
      setConnectionText("Backend rejected experiment")
      return
    }
    const experiment = await response.json()
    setExperimentId(experiment.id)
    const source = new EventSource(`${API_URL}/experiments/${experiment.id}/events`)
    sourceRef.current = source
    source.onmessage = (event) => {
      const message = JSON.parse(event.data)
      if (message.type === "result") {
        resultRef.current[message.algorithm as Algorithm] = {
          ...message,
          elapsed_seconds: message.runtime_seconds,
          status: "finished",
        }
        return
      }
      if (message.type === "stopped") {
        setStates((current) => ({
          ...current,
          [message.algorithm]: {
            ...current[message.algorithm as Algorithm],
            status: "stopped",
          },
        }))
        return
      }
      if (message.type === "error") {
        setConnectionText(`Run failed: ${message.detail}`)
        setStates((current) => ({
          ...current,
          [message.algorithm]: {
            ...current[message.algorithm as Algorithm],
            status: "disconnected",
          },
        }))
        return
      }
      if (message.algorithm && message.best_chromosome) {
        queueRef.current.push({ ...message, history_point: message.history_point })
      }
    }
    source.onerror = () => setConnectionText("Stream reconnecting")
  }

  const control = async (
    action: "pause" | "resume" | "step" | "step-generation" | "stop",
  ) => {
    if (!experimentId) return
    await fetch(`${API_URL}/experiments/${experimentId}/${action}`, { method: "POST" })
    if (action === "pause" || action === "resume") {
      setStates((current) => ({
        simple: {
          ...current.simple,
          status: current.simple.status === "finished" ? "finished" : action === "pause" ? "paused" : "running",
        },
        "cg-ga": {
          ...current["cg-ga"],
          status: current["cg-ga"].status === "finished" ? "finished" : action === "pause" ? "paused" : "running",
        },
      }))
    }
  }

  const reset = async () => {
    if (experimentId) await control("stop")
    sourceRef.current?.close()
    queueRef.current = []
    resultRef.current = {}
    setExperimentId(null)
    setStates({
      simple: emptyState("simple"),
      "cg-ga": emptyState("cg-ga"),
    })
  }

  const thresholdRequest = (state: AlgorithmState) =>
    state.history.find((point) => point.best_fitness <= settings.threshold)?.requests

  const exportResults = (format: "json" | "csv") => {
    const rows = ALGORITHMS.map((algorithm) => {
      const state = states[algorithm]
      return {
        algorithm: algorithmName(algorithm),
        seed_count: state.seed_count ?? 1,
        seeds: state.seed_values?.join(";") ?? String(settings.seed),
        best_fitness: state.best_fitness,
        test_rmse: state.test_rmse,
        selected_features: state.selected_count,
        percent_removed: (1 - state.selected_count / 50) * 100,
        threshold_requests: thresholdRequest(state) ?? "Not reached",
        unique_evaluations: state.unique_evaluations,
        cache_hits: state.cache_hits,
        runtime_seconds: state.runtime_seconds ?? state.elapsed_seconds,
        chromosome: state.best_chromosome.join(""),
      }
    })
    const content =
      format === "json"
        ? JSON.stringify(rows, null, 2)
        : [
            Object.keys(rows[0]).join(","),
            ...rows.map((row) => Object.values(row).join(",")),
          ].join("\n")
    const blob = new Blob([content], {
      type: format === "json" ? "application/json" : "text/csv",
    })
    const anchor = document.createElement("a")
    anchor.href = URL.createObjectURL(blob)
    anchor.download = `ga-comparison.${format}`
    anchor.click()
    URL.revokeObjectURL(anchor.href)
  }

  const bothFinished = ALGORITHMS.every(
    (algorithm) => states[algorithm].status === "finished",
  )
  const thresholdSimple = thresholdRequest(states.simple)
  const thresholdCG = thresholdRequest(states["cg-ga"])
  const thresholdDifference =
    thresholdSimple && thresholdCG
      ? ((thresholdSimple - thresholdCG) / thresholdSimple) * 100
      : null

  return (
    <main className="dashboard-shell">
      <header className="topbar">
        <div className="brand">
          <Image
            alt=""
            className="brand-icon"
            height={38}
            priority
            src="/app-icon.png"
            width={38}
          />
          <div>
            <strong>Feature Selection Lab</strong>
            <span>Simple GA vs correlation-guided GA</span>
          </div>
        </div>
        <div className={`connection ${connected ? "online" : ""}`}>
          <i />
          {connectionText}
        </div>
      </header>

      <nav className="dashboard-tabs" aria-label="Main navigation" role="tablist">
        <button
          aria-selected={activeTab === "simulation"}
          className={activeTab === "simulation" ? "active" : ""}
          id="simulation-tab"
          onClick={() => setActiveTab("simulation")}
          role="tab"
          type="button"
        >
          Feature Selection
        </button>
        <button
          aria-selected={activeTab === "dataset"}
          className={activeTab === "dataset" ? "active" : ""}
          id="dataset-tab"
          onClick={() => setActiveTab("dataset")}
          role="tab"
          type="button"
        >
          Dataset
        </button>
      </nav>

      <div className="dashboard" hidden={activeTab !== "simulation"} role="tabpanel" aria-labelledby="simulation-tab">
        <section className="hero-row">
          <div>
            <p className="eyebrow">Interactive evolution simulator</p>
            <h1>Matched-budget feature selection</h1>
            <p>Actual Python execution · 50 features · held-out test evaluation</p>
          </div>
          <div className="controls">
            <button disabled={!connected} onClick={() => begin(ALGORITHMS)} type="button">Run both</button>
            <button disabled={!connected} onClick={() => begin(["simple"])} type="button">Run Simple GA</button>
            <button disabled={!connected} onClick={() => begin(["cg-ga"])} type="button">Run CG-GA</button>
            <span />
            <button className="secondary" disabled={!experimentId} onClick={() => control("pause")} type="button">Pause</button>
            <button className="secondary" disabled={!experimentId} onClick={() => control("resume")} type="button">Resume</button>
            <button className="secondary" disabled={!experimentId} onClick={() => control("step")} type="button">Step evaluation</button>
            <button className="secondary" disabled={!experimentId} onClick={() => control("step-generation")} type="button">Step generation</button>
            <button className="secondary" onClick={reset} type="button">Reset</button>
            <label className="speed">
              <span>Playback</span>
              <select value={speed} onChange={(event) => setSpeed(event.target.value)}>
                <option value="0.5">0.5×</option>
                <option value="1">1×</option>
                <option value="2">2×</option>
                <option value="5">5×</option>
                <option value="max">Maximum</option>
              </select>
            </label>
            <button className="secondary" onClick={() => document.documentElement.requestFullscreen()} type="button">Fullscreen</button>
          </div>
        </section>

        {!connected && (
          <section className="offline-banner">
            <strong>Python engine not connected.</strong>
            <span>Start the FastAPI service in <code>backend/</code>. No demonstration data will be substituted.</span>
            <button onClick={checkHealth} type="button">Retry</button>
          </section>
        )}

        <section className="settings-bar">
          <button onClick={() => setSettingsOpen(!settingsOpen)} type="button">
            Experimental parameters <span>{settingsOpen ? "Hide" : "Edit"}</span>
          </button>
          <div>
            <span>Population <b>{settings.population_size}</b></span>
            <span>Tournament <b>{settings.tournament_size}</b></span>
            <span>Crossover <b>{settings.crossover_probability.toFixed(2)}</b></span>
            <span>Mutation <b>{settings.mutation_probability.toFixed(2)}</b></span>
            <span>Budget <b>{settings.budget.toLocaleString()}</b></span>
            <span>Seeds <b>{settings.seed_count} from {settings.seed}</b></span>
          </div>
        </section>
        {settingsOpen && (
          <section className="panel settings-panel">
            {(
              [
                [
                  "population_size",
                  "Population size",
                  4,
                  200,
                  1,
                  "Number of candidate feature subsets maintained each generation. Larger populations explore more possibilities but take longer to evaluate.",
                ],
                [
                  "budget",
                  "Evaluation request budget",
                  40,
                  100000,
                  10,
                  "Maximum candidate evaluation requests per algorithm for each seed. Both algorithms receive the same request budget.",
                ],
                [
                  "feature_penalty",
                  "Feature penalty",
                  0,
                  10,
                  0.01,
                  "Weight for subset size in fitness J. Increasing it favors smaller feature sets, potentially at some cost to prediction error.",
                ],
                [
                  "tournament_size",
                  "Tournament size",
                  2,
                  settings.population_size,
                  1,
                  "Number of candidates sampled to compete when choosing a parent. Larger tournaments apply stronger selection pressure.",
                ],
                [
                  "crossover_probability",
                  "Crossover probability",
                  0,
                  1,
                  0.01,
                  "Chance that two selected parents are combined to create a child; otherwise a parent is copied.",
                ],
                [
                  "mutation_probability",
                  "Mutation probability",
                  0,
                  1,
                  0.01,
                  "Chance that a child receives a feature-bit mutation, introducing a small change to its subset.",
                ],
                [
                  "seed",
                  "Starting seed",
                  0,
                  1000000,
                  1,
                  "First random seed used. Additional runs use consecutive seed values so results can be averaged reproducibly.",
                ],
                [
                  "seed_count",
                  "Number of seeds to average",
                  1,
                  20,
                  1,
                  "Number of consecutive seeded runs. Summary metrics and feature/population maps are averaged across these runs.",
                ],
                [
                  "threshold",
                  "Reference threshold J",
                  0,
                  10,
                  0.01,
                  "Reference line used in the convergence chart to compare fitness values; it does not change either algorithm.",
                ],
              ] as const
            ).map(([key, label, min, max, step, description]) => (
              <label key={key}>
                <span className="parameter-label">
                  {label}
                  <ParameterHelp description={description} label={label} />
                </span>
                <input
                  max={max}
                  min={min}
                  step={step}
                  type="number"
                  value={settings[key]}
                  onChange={(event) => {
                    const value = Number(event.target.value)
                    setSettings((current) => ({
                      ...current,
                      [key]: value,
                      ...(key === "population_size"
                        ? { tournament_size: Math.min(current.tournament_size, value) }
                        : {}),
                    }))
                  }}
                />
              </label>
            ))}
            <div className="settings-reset">
              <button
                onClick={() => setSettings({ ...DEFAULT_SETTINGS })}
                type="button"
              >
                Reset to defaults
              </button>
            </div>
            <p>Runs the starting seed and the next N − 1 consecutive seeds (maximum 20); charts, feature maps, population maps, and final metrics show per-seed averages. Fixed by source: 50 features, 5–30 initial selections, elitism 1, guided initialization 0.75, conditional guided mutation 0.70, 30% random fallback inside CG-GA guided mutation, 5-fold CV, linear regression.</p>
          </section>
        )}

        <div className="algorithm-grid">
          {ALGORITHMS.map((algorithm) => (
            <AlgorithmPanel
              key={algorithm}
              metric={metric[algorithm]}
              onMetric={(nextMetric) => setMetric({ ...metric, [algorithm]: nextMetric })}
              onSelectFeature={(feature) => {
                setSelectedFeature(feature)
                setInspectorAlgorithm(algorithm)
              }}
              selectedFeature={selectedFeature}
              state={states[algorithm]}
            />
          ))}
        </div>

        <div className="main-chart-grid">
          <Chart
            height={230}
            metric="best_fitness"
            states={states}
            threshold={settings.threshold}
            title="Best-so-far convergence"
          />
          <FeatureInspector feature={selectedFeature} state={states[inspectorAlgorithm]} />
        </div>

        <section className="threshold-strip">
          <div><span>Simple GA to J ≤ {settings.threshold}</span><strong>{thresholdSimple?.toLocaleString() ?? "Not reached"}</strong></div>
          <div><span>CG-GA to J ≤ {settings.threshold}</span><strong>{thresholdCG?.toLocaleString() ?? "Not reached"}</strong></div>
          <div><span>Request difference</span><strong>{thresholdDifference == null ? "Pending" : `${Math.abs(thresholdDifference).toFixed(1)}% ${thresholdDifference >= 0 ? "fewer for CG-GA" : "fewer for Simple GA"}`}</strong></div>
        </section>

        <div className="small-chart-grid">
          <Chart height={170} metric="selected_count" states={states} title="Selected feature count" />
          <Chart height={170} metric="diversity" states={states} title="Population diversity" />
        </div>

        <PopulationHeatmap states={states} />

        <section className="panel results">
          <div className="section-heading">
            <div>
              <p className="eyebrow">
                Average over {states.simple.seed_count ?? settings.seed_count} seed
                {(states.simple.seed_count ?? settings.seed_count) === 1 ? "" : "s"}
                {states.simple.seed_values?.length
                  ? ` · ${states.simple.seed_values[0]}–${states.simple.seed_values[states.simple.seed_values.length - 1]}`
                  : ""}
              </p>
              <h3>Final results comparison</h3>
            </div>
            <div className="export-actions">
              <button disabled={!bothFinished} onClick={() => exportResults("csv")} type="button">Export CSV</button>
              <button disabled={!bothFinished} onClick={() => exportResults("json")} type="button">Export JSON</button>
            </div>
          </div>
          <div className="table-wrap">
            <table>
              <thead><tr><th>Metric</th><th>Simple GA</th><th>CG-GA</th></tr></thead>
              <tbody>
                {[
                  ["Final best fitness (average)", fmt(states.simple.best_fitness, 6), fmt(states["cg-ga"].best_fitness, 6)],
                  ["Held-out test RMSE (average)", fmt(states.simple.test_rmse, 6), fmt(states["cg-ga"].test_rmse, 6)],
                  ["Selected features (average)", states.simple.requests ? fmt(states.simple.selected_count, 2) : "—", states["cg-ga"].requests ? fmt(states["cg-ga"].selected_count, 2) : "—"],
                  ["Features removed (average)", states.simple.requests ? `${((1 - states.simple.selected_count / 50) * 100).toFixed(1)}%` : "—", states["cg-ga"].requests ? `${((1 - states["cg-ga"].selected_count / 50) * 100).toFixed(1)}%` : "—"],
                  [`Requests to J ≤ ${settings.threshold}`, thresholdSimple ?? "Not reached", thresholdCG ?? "Not reached"],
                  ["Unique evaluations (average)", states.simple.unique_evaluations || "—", states["cg-ga"].unique_evaluations || "—"],
                  ["Cache hits (average)", states.simple.cache_hits || "—", states["cg-ga"].cache_hits || "—"],
                  ["Computation time (average)", states.simple.requests ? `${fmt(states.simple.runtime_seconds ?? states.simple.elapsed_seconds, 2)} s` : "—", states["cg-ga"].requests ? `${fmt(states["cg-ga"].runtime_seconds ?? states["cg-ga"].elapsed_seconds, 2)} s` : "—"],
                ].map(([label, simple, cg]) => (
                  <tr key={label}><th>{label}</th><td>{simple}</td><td>{cg}</td></tr>
                ))}
              </tbody>
            </table>
          </div>
        </section>

        <section className="panel technical-guide">
          <div className="section-heading">
            <div>
              <p className="eyebrow">Reading the simulator</p>
              <h3>Feature and metric guide</h3>
            </div>
          </div>
          <div className="technical-grid">
            <article className="technical-item">
              <h4><i className="technical-swatch green" />Selected feature</h4>
              <p>With one seed, green means this feature is selected in the best chromosome. With multiple seeds, green fill intensity is the share of best chromosomes selecting it; a green outline marks selection in at least half the seeds. Dark means it was selected rarely or never.</p>
            </article>
            <article className="technical-item">
              <h4><i className="technical-swatch dark" />Percentage shown</h4>
              <p>The percentage represents the currently selected metric for that feature. It can be population selection frequency, absolute Pearson relevance, feature redundancy, or normalized mutation probability. It is not the probability that the feature is permanently selected.</p>
            </article>
            <article className="technical-item">
              <h4><i className="technical-swatch blue" />Most recent offspring difference</h4>
              <p>The blue corner dot marks a feature where the latest offspring differs from the current best chromosome: 1 changed to 0 or 0 changed to 1. It is not an independent fitness value.</p>
            </article>
            <article className="technical-item">
              <h4><i className="technical-swatch purple" />Purple guided mutation</h4>
              <p>Purple indicates that CG-GA just changed a feature using relevance and redundancy-weighted probabilities. It was not a completely random one-bit choice.</p>
            </article>
            <article className="technical-item">
              <h4><i className="technical-swatch orange" />Orange random mutation</h4>
              <p>Orange means that the latest change used the random mutation operator. In CG-GA, random mutation is also used with a 30% probability inside guided-mutation attempts.</p>
            </article>
            <article className="technical-item">
              <h4><i className="technical-swatch" />Green/red change state</h4>
              <p>A green change outline means the latest mutation added the feature; a red outline means it removed the feature. The feature-fill state always shows the current best chromosome, not merely the latest mutation.</p>
            </article>
            <article className="technical-item">
              <h4>Fitness J</h4>
              <p>J combines five-fold cross-validation RMSE with a feature-count penalty: J = CV RMSE / baseline all-feature RMSE + feature penalty × selected features / 50. Lower is better.</p>
            </article>
            <article className="technical-item">
              <h4>Selected feature count and diversity</h4>
              <p>Selected count is the number of 1 bits in the best chromosome. Population diversity is the average Hamming distance between chromosome pairs, from 0 for identical masks to 1 for maximally different masks.</p>
            </article>
            <article className="technical-item">
              <h4>Selection frequency</h4>
              <p>This is the fraction of the current population that has this feature switched on. For example, 70% means 28 of 40 chromosomes contain it. For multiple seeds, this percentage is averaged across each seed’s population at the same evaluation request. It is not a future selection guarantee.</p>
            </article>
            <article className="technical-item">
              <h4>Relevance and redundancy</h4>
              <p>Absolute Pearson relevance is |r| between this feature and Target in development data; its sign is intentionally removed because strong positive and negative associations are both relevant. Redundancy is the largest |r| between this feature and another feature selected in the current best chromosome. Neither value proves causation.</p>
            </article>
            <article className="technical-item">
              <h4>Normalized mutation probability</h4>
              <p>For CG-GA, this is the normalized probability of an eligible feature being selected by the guided add/remove operator. An excluded feature shows its add probability; an included feature shows its remove probability. Eligible probabilities sum to 100% separately for each operation. Simple GA instead chooses any of 50 bits uniformly (2% per bit) when random mutation occurs.</p>
            </article>
            <article className="technical-item">
              <h4>Mutation weights</h4>
              <p>CG-GA addition weights are (0.05 + relevance) × (1 − 0.7 × redundancy). Removal weights are (0.05 + 1 − relevance) × (1 + redundancy). Normalized probability is each eligible feature’s raw weight divided by the sum of eligible weights.</p>
            </article>
            <article className="technical-item">
              <h4>Evaluation requests and cache hits</h4>
              <p>One fitness request evaluates or retrieves one candidate mask. A cache hit means that exact mask was already evaluated, so it does not require another unique cross-validation. Unique evaluations count new masks only.</p>
            </article>
            <article className="technical-item">
              <h4>Tournament, crossover, and mutation settings</h4>
              <p>Tournament size is how many candidates compete in each parent selection. Crossover probability is the chance to combine two parents with uniform crossover; otherwise one parent is copied. Mutation probability is the chance to flip one feature bit in a child. These controls are applied equally to both algorithms.</p>
            </article>
            <article className="technical-item">
              <h4>Seed averages and map fills</h4>
              <p>The starting seed and consecutive seeds are run independently, up to 20 total. Curves and numeric results average matching evaluation requests across runs. Green feature-fill intensity shows the fraction of final best masks selecting that feature; the population heatmap averages the same population slot across seeds.</p>
            </article>
            <article className="technical-item">
              <h4>Threshold and charts</h4>
              <p>The threshold is the J value you want to reach. The threshold strip reports the first candidate request at which each method reaches it. Dashed threshold lines and best-so-far charts use the cumulative candidate-request count as the x-axis.</p>
            </article>
            <article className="technical-item">
              <h4>Held-out evaluation and multi-seed scope</h4>
              <p>Test RMSE and R² use each seed’s final best mask on the held-out test rows and are averaged across the configured seeds. The dashboard supports 1–20 consecutive seeds (10 by default); the previous CSV folders reported averages for seeds 100–109. Held-out values never influence feature selection.</p>
            </article>
            <article className="technical-item">
              <h4>Final results: best fitness and test RMSE</h4>
              <p>Final best fitness is the mean of the per-seed lowest cross-validation objective J values (lower is better). Held-out test RMSE is averaged across final per-seed models, in Target units; test values are not used to select features.</p>
            </article>
            <article className="technical-item">
              <h4>Final results: selected and removed features</h4>
              <p>Selected features counts the 1 bits in a final best chromosome; for multiple seeds the table reports the arithmetic mean, so it may be fractional. Features removed is the corresponding average percentage of the original 50 inputs excluded.</p>
            </article>
            <article className="technical-item">
              <h4>Final results: threshold requests</h4>
              <p>Requests to J ≤ threshold is the first candidate request where the displayed mean best-so-far curve reaches the configured reference value. “Not reached” means the average curve did not meet it before the budget ended; individual seeds may have reached it earlier or later.</p>
            </article>
            <article className="technical-item">
              <h4>Final results: unique evaluations and cache hits</h4>
              <p>Unique evaluations and cache hits are averaged across the seed runs. Unique evaluations count masks requiring fresh five-fold cross-validation; cache hits count requests reusing a previously calculated fitness. Per-seed requests each use the configured evaluation budget.</p>
            </article>
            <article className="technical-item">
              <h4>Final results: computation time</h4>
              <p>Computation time is the backend algorithm’s elapsed runtime, excluding the visual playback delay. Pause time is excluded. It can vary with computer load and is not an optimization-quality measure.</p>
            </article>
          </div>
        </section>
      </div>
      {activeTab === "dataset" && <DatasetExplorer />}
    </main>
  )
}
