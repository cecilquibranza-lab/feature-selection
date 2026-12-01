'use client'

import { useEffect, useMemo, useState } from 'react'

type Partition = 'development' | 'full'
type Feature = {
  name: string
  mean: number
  median: number
  variance: number
  standard_deviation: number
  minimum: number
  maximum: number
  q1: number
  q3: number
  skewness: number
  kurtosis: number
  missing_values: number
  target_correlation: number
  absolute_target_correlation: number
  histogram: { edges: number[]; density: number[] }
  curve_x: number[]
  gaussian_density: number[]
  kde_density: number[]
}
type Overview = {
  filename: string
  records: number
  input_features: number
  target: string
  missing_values: number
  development_records: number
  test_records: number
  columns: string[]
}
type Analysis = {
  partition: Partition
  records: number
  features: Feature[]
  correlation_matrix: number[][]
  target_ranking: Array<{
    name: string
    signed_correlation: number
    absolute_correlation: number
  }>
}
type Detail = {
  partition: Partition
  feature: Feature
  observations: number[]
  target: number[]
  trendline: { slope: number; intercept: number }
  most_correlated_features: Array<{ name: string; correlation: number }>
}
type Records = {
  columns: string[]
  rows: Array<Record<string, string | number | null>>
  total: number
  page: number
  page_size: number
}

const API_URL = process.env.NEXT_PUBLIC_GA_API_URL || 'http://localhost:8000'

function number(value: number, digits = 4) {
  return Number.isFinite(value) ? value.toFixed(digits) : '—'
}

function DistributionChart({
  feature,
  histogram,
  kde,
  gaussian,
}: {
  feature: Feature
  histogram: boolean
  kde: boolean
  gaussian: boolean
}) {
  const width = 520
  const height = 170
  const left = 34
  const right = 8
  const top = 8
  const bottom = 25
  const xValues = feature.curve_x
  const densities = [
    ...(histogram ? feature.histogram.density : []),
    ...(kde ? feature.kde_density : []),
    ...(gaussian ? feature.gaussian_density : []),
  ]
  const maxY = Math.max(0.000001, ...densities) * 1.12
  const xMin = feature.minimum
  const xMax = feature.maximum
  const plotWidth = width - left - right
  const plotHeight = height - top - bottom
  const x = (value: number) => left + ((value - xMin) / Math.max(1e-12, xMax - xMin)) * plotWidth
  const y = (value: number) => top + (1 - value / maxY) * plotHeight
  const line = (values: number[]) =>
    values.map((value, index) => `${index ? 'L' : 'M'}${x(xValues[index])},${y(value)}`).join(' ')
  const binWidth = plotWidth / feature.histogram.density.length

  return (
    <svg
      className="dataset-chart"
      viewBox={`0 0 ${width} ${height}`}
      role="img"
      aria-label={`Probability density distribution for ${feature.name}`}
    >
      {[0, 0.5, 1].map((fraction) => {
        const gridY = top + fraction * plotHeight
        return (
          <g key={fraction}>
            <line className="chart-grid" x1={left} x2={width - right} y1={gridY} y2={gridY} />
            <text className="chart-label" x={left - 5} y={gridY + 3} textAnchor="end">
              {number(maxY * (1 - fraction), 2)}
            </text>
          </g>
        )
      })}
      {histogram &&
        feature.histogram.density.map((density, index) => (
          <rect
            key={index}
            x={left + index * binWidth + 0.5}
            y={y(density)}
            width={Math.max(1, binWidth - 1)}
            height={Math.max(0, top + plotHeight - y(density))}
            fill="#388bfd"
            fillOpacity="0.62"
          >
            <title>
              {feature.name}: {number(feature.histogram.edges[index], 3)}–
              {number(feature.histogram.edges[index + 1], 3)}, density {number(density, 4)}
            </title>
          </rect>
        ))}
      {kde && <path d={line(feature.kde_density)} fill="none" stroke="#a371f7" strokeWidth="2.2" />}
      {gaussian && (
        <path
          d={line(feature.gaussian_density)}
          fill="none"
          stroke="#d29922"
          strokeWidth="1.8"
          strokeDasharray="5 4"
        />
      )}
      <line
        className="chart-axis"
        x1={left}
        x2={width - right}
        y1={top + plotHeight}
        y2={top + plotHeight}
      />
      <text className="chart-label" x={left} y={height - 6}>
        {number(xMin, 2)}
      </text>
      <text className="chart-label" x={width - right} y={height - 6} textAnchor="end">
        {number(xMax, 2)}
      </text>
    </svg>
  )
}

function ScatterChart({ detail, showTrendline }: { detail: Detail; showTrendline: boolean }) {
  const width = 680
  const height = 230
  const pad = { left: 44, right: 12, top: 10, bottom: 30 }
  const xMin = Math.min(...detail.observations)
  const xMax = Math.max(...detail.observations)
  const yMin = Math.min(...detail.target)
  const yMax = Math.max(...detail.target)
  const x = (value: number) =>
    pad.left + ((value - xMin) / Math.max(1e-12, xMax - xMin)) * (width - pad.left - pad.right)
  const y = (value: number) =>
    pad.top + (1 - (value - yMin) / Math.max(1e-12, yMax - yMin)) * (height - pad.top - pad.bottom)
  const stride = Math.max(1, Math.ceil(detail.observations.length / 500))
  const points = detail.observations.filter((_, index) => index % stride === 0)
  const targets = detail.target.filter((_, index) => index % stride === 0)
  const trendStart = detail.trendline.slope * xMin + detail.trendline.intercept
  const trendEnd = detail.trendline.slope * xMax + detail.trendline.intercept
  return (
    <svg
      className="dataset-chart"
      viewBox={`0 0 ${width} ${height}`}
      role="img"
      aria-label={`Scatter plot of ${detail.feature.name} against Target`}
    >
      {[0, 0.5, 1].map((fraction) => {
        const gridY = pad.top + fraction * (height - pad.top - pad.bottom)
        return (
          <line
            className="chart-grid"
            key={fraction}
            x1={pad.left}
            x2={width - pad.right}
            y1={gridY}
            y2={gridY}
          />
        )
      })}
      {points.map((value, index) => (
        <circle
          key={index}
          cx={x(value)}
          cy={y(targets[index])}
          r="2"
          fill="#58a6ff"
          fillOpacity="0.36"
        >
          <title>
            {detail.feature.name}: {number(value, 3)}, Target: {number(targets[index], 3)}
          </title>
        </circle>
      ))}
      {showTrendline && (
        <line
          x1={x(xMin)}
          y1={y(trendStart)}
          x2={x(xMax)}
          y2={y(trendEnd)}
          stroke="#d29922"
          strokeWidth="2"
        />
      )}
      <line
        className="chart-axis"
        x1={pad.left}
        x2={width - pad.right}
        y1={height - pad.bottom}
        y2={height - pad.bottom}
      />
      <text className="chart-label" x={width / 2} y={height - 5} textAnchor="middle">
        {detail.feature.name}
      </text>
      <text
        className="chart-label"
        x="7"
        y={height / 2}
        transform={`rotate(-90 7 ${height / 2})`}
        textAnchor="middle"
      >
        Target
      </text>
    </svg>
  )
}

function CorrelationHeatmap({ analysis }: { analysis: Analysis }) {
  const [mode, setMode] = useState<'signed' | 'absolute'>('signed')
  const [hovered, setHovered] = useState<{ row: number; column: number } | null>(null)
  const cell = 14
  const offset = 40
  const size = offset + cell * analysis.features.length
  const coefficient =
    hovered == null ? null : analysis.correlation_matrix[hovered.row][hovered.column]
  const color = (value: number) => {
    if (mode === 'absolute') {
      return `rgba(88, 166, 255, ${0.08 + Math.abs(value) * 0.82})`
    }
    const strength = Math.min(1, Math.abs(value))
    return value < 0
      ? `rgba(248, 81, 73, ${0.08 + strength * 0.82})`
      : `rgba(63, 185, 80, ${0.08 + strength * 0.82})`
  }
  return (
    <section className="panel dataset-panel">
      <div className="section-heading">
        <div>
          <p className="eyebrow">Feature-to-feature relationships</p>
          <h3>Pearson correlation heatmap</h3>
        </div>
        <label className="dataset-inline-control">
          <span>Scale</span>
          <select
            value={mode}
            onChange={(event) => setMode(event.target.value as 'signed' | 'absolute')}
          >
            <option value="signed">Signed Pearson</option>
            <option value="absolute">Absolute Pearson</option>
          </select>
        </label>
      </div>
      <div className="heatmap-scroll">
        <svg
          viewBox={`0 0 ${size} ${size}`}
          role="img"
          aria-label={`${mode} Pearson correlation matrix`}
        >
          {analysis.features.map((feature, index) => (
            <g key={feature.name}>
              <text
                className="heatmap-axis-label"
                x={offset - 5}
                y={offset + index * cell + cell * 0.75}
                textAnchor="end"
              >
                {index + 1}
              </text>
              <text
                className="heatmap-axis-label"
                x={offset + index * cell + cell * 0.65}
                y={offset - 5}
                transform={`rotate(-55 ${offset + index * cell + cell * 0.65} ${offset - 5})`}
              >
                {index + 1}
              </text>
              {analysis.features.map((other, column) => {
                const signed = analysis.correlation_matrix[index][column]
                const value = mode === 'signed' ? signed : Math.abs(signed)
                return (
                  <rect
                    key={`${feature.name}-${other.name}`}
                    x={offset + column * cell}
                    y={offset + index * cell}
                    width={cell - 1}
                    height={cell - 1}
                    fill={color(value)}
                    onMouseEnter={() => setHovered({ row: index, column })}
                    onFocus={() => setHovered({ row: index, column })}
                    tabIndex={0}
                    aria-label={`${feature.name} and ${other.name}: ${signed.toFixed(4)}`}
                  >
                    <title>
                      {feature.name} × {other.name}: r = {signed.toFixed(4)}; |r| ={' '}
                      {Math.abs(signed).toFixed(4)}
                    </title>
                  </rect>
                )
              })}
            </g>
          ))}
        </svg>
      </div>
      <p className="dataset-note">
        {hovered && coefficient != null
          ? `${analysis.features[hovered.row].name} × ${analysis.features[hovered.column].name}: r = ${coefficient.toFixed(4)} · |r| = ${Math.abs(coefficient).toFixed(4)}. In CG-GA, these feature-to-feature relationships describe redundancy with other selected inputs.`
          : 'Hover or focus a cell to inspect the two features and their correlation. Red/green show negative/positive signed correlation; blue intensity shows absolute strength. CG-GA uses feature-to-feature correlation as redundancy; the Target ranking beside it shows feature relevance.'}
      </p>
    </section>
  )
}

export default function DatasetExplorer() {
  const [overview, setOverview] = useState<Overview | null>(null)
  const [analysis, setAnalysis] = useState<Analysis | null>(null)
  const [detail, setDetail] = useState<Detail | null>(null)
  const [partition, setPartition] = useState<Partition>('development')
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState('')
  const [retry, setRetry] = useState(0)
  const [search, setSearch] = useState('')
  const [sort, setSort] = useState('name')
  const [minimumCorrelation, setMinimumCorrelation] = useState('all')
  const [showHistogram, setShowHistogram] = useState(true)
  const [showKde, setShowKde] = useState(true)
  const [showGaussian, setShowGaussian] = useState(true)
  const [showTrendline, setShowTrendline] = useState(true)
  const [records, setRecords] = useState<Records | null>(null)
  const [tableSearch, setTableSearch] = useState('')
  const [tablePage, setTablePage] = useState(1)
  const [tableSort, setTableSort] = useState('Feature1')
  const [tableOrder, setTableOrder] = useState<'asc' | 'desc'>('asc')

  useEffect(() => {
    let active = true
    setLoading(true)
    setError('')
    Promise.all([
      fetch(`${API_URL}/dataset/overview`).then(async (response) => {
        if (!response.ok) throw new Error('Could not load dataset overview.')
        return (await response.json()) as Overview
      }),
      fetch(`${API_URL}/dataset/analysis?partition=${partition}`).then(async (response) => {
        if (!response.ok) throw new Error('Could not calculate dataset distributions.')
        return (await response.json()) as Analysis
      }),
    ])
      .then(([nextOverview, nextAnalysis]) => {
        if (!active) return
        setOverview(nextOverview)
        setAnalysis(nextAnalysis)
        setLoading(false)
      })
      .catch((cause: unknown) => {
        if (!active) return
        setError(cause instanceof Error ? cause.message : 'Dataset request failed.')
        setLoading(false)
      })
    return () => {
      active = false
    }
  }, [partition, retry])

  useEffect(() => {
    if (!analysis || !detail) return
    let active = true
    fetch(`${API_URL}/dataset/features/${detail.feature.name}?partition=${partition}`)
      .then(async (response) => {
        if (!response.ok) throw new Error('Could not load feature details.')
        return (await response.json()) as Detail
      })
      .then((nextDetail) => {
        if (active) setDetail(nextDetail)
      })
      .catch((cause: unknown) => {
        if (active) setError(cause instanceof Error ? cause.message : 'Feature request failed.')
      })
    return () => {
      active = false
    }
  }, [partition, analysis])

  useEffect(() => {
    let active = true
    const timer = window.setTimeout(() => {
      const params = new URLSearchParams({
        search: tableSearch,
        sort: tableSort,
        order: tableOrder,
        page: String(tablePage),
        page_size: '25',
      })
      fetch(`${API_URL}/dataset/records?${params}`)
        .then(async (response) => {
          if (!response.ok) throw new Error('Could not load dataset records.')
          return (await response.json()) as Records
        })
        .then((data) => {
          if (active) setRecords(data)
        })
        .catch((cause: unknown) => {
          if (active) setError(cause instanceof Error ? cause.message : 'Records request failed.')
        })
    }, 180)
    return () => {
      active = false
      window.clearTimeout(timer)
    }
  }, [tableSearch, tableSort, tableOrder, tablePage])

  const visibleFeatures = useMemo(() => {
    if (!analysis) return []
    const query = search.trim().toLowerCase()
    const minimum = minimumCorrelation === 'all' ? 0 : Number(minimumCorrelation)
    return analysis.features
      .filter(
        (feature) =>
          feature.name.toLowerCase().includes(query) &&
          feature.absolute_target_correlation >= minimum,
      )
      .sort((a, b) => {
        if (sort === 'relevance')
          return b.absolute_target_correlation - a.absolute_target_correlation
        if (sort === 'mean') return a.mean - b.mean
        if (sort === 'deviation') return b.standard_deviation - a.standard_deviation
        return a.name.localeCompare(b.name, undefined, { numeric: true })
      })
  }, [analysis, search, sort, minimumCorrelation])

  const selectFeature = (featureName: string) => {
    setDetail(null)
    fetch(`${API_URL}/dataset/features/${featureName}?partition=${partition}`)
      .then(async (response) => {
        if (!response.ok) throw new Error('Could not load feature details.')
        return (await response.json()) as Detail
      })
      .then(setDetail)
      .catch((cause: unknown) =>
        setError(cause instanceof Error ? cause.message : 'Feature request failed.'),
      )
  }

  const toggleSort = (column: string) => {
    if (tableSort === column) setTableOrder((current) => (current === 'asc' ? 'desc' : 'asc'))
    else {
      setTableSort(column)
      setTableOrder('asc')
    }
    setTablePage(1)
  }

  return (
    <main className="dataset-dashboard">
      <section className="dataset-heading">
        <div>
          <p className="eyebrow">Exploratory data analysis</p>
          <h1>Industrial dataset</h1>
          <p>
            Inspect observed feature distributions and the statistical relationships used by CG-GA.
          </p>
        </div>
        <label className="dataset-inline-control">
          <span>Descriptive analysis</span>
          <select
            value={partition}
            onChange={(event) => {
              setPartition(event.target.value as Partition)
              setDetail(null)
            }}
          >
            <option value="development">Development partition</option>
            <option value="full">Full dataset</option>
          </select>
        </label>
      </section>
      <p className="dataset-note">
        The CG-GA feature-selection run always uses the development partition and never uses
        held-out test values to optimize. Full-dataset mode is for exploratory descriptions only.
      </p>
      {error && (
        <div className="offline-banner">
          <strong>Dataset error.</strong>
          <span>{error}</span>
          <button onClick={() => setRetry((value) => value + 1)} type="button">
            Retry
          </button>
        </div>
      )}
      {loading && (
        <section className="panel dataset-panel">
          <p className="dataset-loading">Loading actual dataset analysis…</p>
        </section>
      )}
      {overview && analysis && (
        <>
          <section className="dataset-overview">
            {[
              ['Dataset file', overview.filename],
              ['Records', overview.records.toLocaleString()],
              ['Input features', String(overview.input_features)],
              ['Target', overview.target],
              ['Missing values', overview.missing_values.toLocaleString()],
              [
                'Development / test',
                `${overview.development_records.toLocaleString()} / ${overview.test_records.toLocaleString()}`,
              ],
            ].map(([label, value]) => (
              <div className="dataset-stat" key={label}>
                <span>{label}</span>
                <strong>{value}</strong>
              </div>
            ))}
          </section>
          <section className="panel dataset-panel">
            <div className="section-heading">
              <div>
                <p className="eyebrow">
                  Observed data · {analysis.records.toLocaleString()} records
                </p>
                <h3>Feature distribution gallery</h3>
              </div>
              <div className="dataset-chart-toggles">
                <label>
                  <input
                    type="checkbox"
                    checked={showHistogram}
                    onChange={(event) => setShowHistogram(event.target.checked)}
                  />
                  Histogram
                </label>
                <label>
                  <input
                    type="checkbox"
                    checked={showKde}
                    onChange={(event) => setShowKde(event.target.checked)}
                  />
                  KDE
                </label>
                <label>
                  <input
                    type="checkbox"
                    checked={showGaussian}
                    onChange={(event) => setShowGaussian(event.target.checked)}
                  />
                  Gaussian reference
                </label>
              </div>
            </div>
            <div className="dataset-controls">
              <label>
                <span>Search feature</span>
                <input
                  value={search}
                  onChange={(event) => setSearch(event.target.value)}
                  placeholder="Feature name"
                />
              </label>
              <label>
                <span>Sort by</span>
                <select value={sort} onChange={(event) => setSort(event.target.value)}>
                  <option value="name">Name</option>
                  <option value="relevance">Target relevance</option>
                  <option value="mean">Mean</option>
                  <option value="deviation">Standard deviation</option>
                </select>
              </label>
              <label>
                <span>Absolute target correlation</span>
                <select
                  value={minimumCorrelation}
                  onChange={(event) => setMinimumCorrelation(event.target.value)}
                >
                  <option value="all">All features</option>
                  <option value="0.1">At least 0.10</option>
                  <option value="0.25">At least 0.25</option>
                  <option value="0.5">At least 0.50</option>
                </select>
              </label>
              <span className="dataset-result-count">{visibleFeatures.length} features</span>
            </div>
            <p className="dataset-note">
              Bars and curves use probability-density normalization. Gaussian overlays are reference
              fits, not an assumption that the feature is normally distributed. The Unnamed: 0 index
              column is excluded from all feature analyses.
            </p>
            <div className="distribution-grid">
              {visibleFeatures.map((feature) => (
                <article
                  className={`distribution-card ${detail?.feature.name === feature.name ? 'active' : ''}`}
                  key={feature.name}
                >
                  <div className="distribution-card-heading">
                    <h4>{feature.name}</h4>
                    <button
                      className="small-action"
                      onClick={() => selectFeature(feature.name)}
                      type="button"
                    >
                      {detail?.feature.name === feature.name ? 'Selected' : 'Inspect'}
                    </button>
                  </div>
                  <button
                    className="distribution-chart-button"
                    onClick={() => selectFeature(feature.name)}
                    type="button"
                    aria-label={`Expand ${feature.name} distribution`}
                  >
                    <DistributionChart
                      feature={feature}
                      histogram={showHistogram}
                      kde={showKde}
                      gaussian={showGaussian}
                    />
                  </button>
                  <div className="distribution-stats">
                    <span>
                      Mean <b>{number(feature.mean, 3)}</b>
                    </span>
                    <span>
                      SD <b>{number(feature.standard_deviation, 3)}</b>
                    </span>
                    <span>
                      |r| target <b>{number(feature.absolute_target_correlation, 3)}</b>
                    </span>
                  </div>
                  <div className="distribution-legend">
                    <span>
                      <i className="legend-histogram" />
                      Histogram
                    </span>
                    <span>
                      <i className="legend-kde" />
                      KDE
                    </span>
                    <span>
                      <i className="legend-gaussian" />
                      Gaussian reference
                    </span>
                  </div>
                </article>
              ))}
            </div>
          </section>
          {detail && (
            <section className="panel dataset-panel feature-detail">
              <div className="section-heading">
                <div>
                  <p className="eyebrow">Expanded feature inspector</p>
                  <h3>{detail.feature.name}</h3>
                </div>
                <button className="small-action" onClick={() => setDetail(null)} type="button">
                  Close
                </button>
              </div>
              <div className="detail-layout">
                <div>
                  <h4>Distribution · probability density</h4>
                  <DistributionChart
                    feature={detail.feature}
                    histogram={showHistogram}
                    kde={showKde}
                    gaussian={showGaussian}
                  />
                  <div className="detail-stat-grid">
                    {[
                      ['Mean', detail.feature.mean],
                      ['Median', detail.feature.median],
                      ['Variance', detail.feature.variance],
                      ['Standard deviation', detail.feature.standard_deviation],
                      ['Minimum', detail.feature.minimum],
                      ['Maximum', detail.feature.maximum],
                      ['25th percentile (Q1)', detail.feature.q1],
                      ['75th percentile (Q3)', detail.feature.q3],
                      ['Skewness', detail.feature.skewness],
                      ['Excess kurtosis', detail.feature.kurtosis],
                      ['Missing values', detail.feature.missing_values],
                      ['Signed target Pearson r', detail.feature.target_correlation],
                      ['Absolute target Pearson |r|', detail.feature.absolute_target_correlation],
                    ].map(([label, value]) => (
                      <div key={label}>
                        <span>{label}</span>
                        <b>{typeof value === 'number' ? number(value, 5) : value}</b>
                      </div>
                    ))}
                  </div>
                </div>
                <div>
                  <div className="section-heading compact-heading">
                    <div>
                      <p className="eyebrow">Feature-target relationship</p>
                      <h4>Scatter plot</h4>
                    </div>
                    <label className="dataset-inline-control">
                      <input
                        type="checkbox"
                        checked={showTrendline}
                        onChange={(event) => setShowTrendline(event.target.checked)}
                      />
                      Linear trend
                    </label>
                  </div>
                  <ScatterChart detail={detail} showTrendline={showTrendline} />
                  <h4>Most correlated other features</h4>
                  <ol className="correlated-list">
                    {detail.most_correlated_features.map((item) => (
                      <li key={item.name}>
                        <span>{item.name}</span>
                        <b>{number(item.correlation, 4)}</b>
                      </li>
                    ))}
                  </ol>
                </div>
              </div>
            </section>
          )}
          <section className="analysis-grid">
            <CorrelationHeatmap analysis={analysis} />
            <section className="panel dataset-panel">
              <div className="section-heading">
                <div>
                  <p className="eyebrow">Feature-to-target relationship</p>
                  <h3>Absolute Pearson relevance</h3>
                </div>
              </div>
              <p className="dataset-note">
                CG-GA relevance is the absolute correlation between each input and Target,
                calculated from development data.
              </p>
              <div className="relevance-chart">
                {analysis.target_ranking.map((item) => (
                  <div
                    className="relevance-row"
                    key={item.name}
                    title={`${item.name}: signed r = ${item.signed_correlation.toFixed(4)}`}
                  >
                    <span>{item.name}</span>
                    <i>
                      <b style={{ width: `${item.absolute_correlation * 100}%` }} />
                    </i>
                    <strong>{item.absolute_correlation.toFixed(3)}</strong>
                  </div>
                ))}
              </div>
            </section>
          </section>
          <section className="panel dataset-panel raw-data">
            <div className="section-heading">
              <div>
                <p className="eyebrow">Original observations</p>
                <h3>Raw dataset</h3>
              </div>
              <a className="small-action" href={`${API_URL}/dataset/export.csv`}>
                Export CSV
              </a>
            </div>
            <div className="dataset-controls">
              <label>
                <span>Search all columns</span>
                <input
                  value={tableSearch}
                  onChange={(event) => {
                    setTableSearch(event.target.value)
                    setTablePage(1)
                  }}
                  placeholder="Search values"
                />
              </label>
              <label>
                <span>Sort column</span>
                <select
                  value={tableSort}
                  onChange={(event) => {
                    setTableSort(event.target.value)
                    setTablePage(1)
                  }}
                >
                  {(records?.columns ?? overview.columns).map((column) => (
                    <option key={column} value={column}>
                      {column}
                    </option>
                  ))}
                </select>
              </label>
              <button
                className="small-action"
                onClick={() => {
                  setTableOrder((current) => (current === 'asc' ? 'desc' : 'asc'))
                  setTablePage(1)
                }}
                type="button"
              >
                Order: {tableOrder}
              </button>
              <span className="dataset-result-count">
                {records?.total.toLocaleString() ?? '…'} records
              </span>
            </div>
            <p className="dataset-note">
              The original index column is shown in this raw-data table for traceability, but is not
              treated as an input feature.
            </p>
            <div className="raw-table-wrap">
              <table className="raw-table">
                <thead>
                  <tr>
                    {(records?.columns ?? overview.columns).map((column) => (
                      <th key={column}>
                        <button onClick={() => toggleSort(column)} type="button">
                          {column}
                          {tableSort === column ? (tableOrder === 'asc' ? ' ↑' : ' ↓') : ''}
                        </button>
                      </th>
                    ))}
                  </tr>
                </thead>
                <tbody>
                  {records?.rows.map((row, rowIndex) => (
                    <tr key={`${row['Unnamed: 0'] ?? 'row'}-${rowIndex}`}>
                      {records.columns.map((column) => (
                        <td key={column}>
                          {row[column] == null
                            ? '—'
                            : typeof row[column] === 'number'
                              ? number(row[column], 5)
                              : row[column]}
                        </td>
                      ))}
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
            <div className="pagination">
              <button
                className="small-action"
                disabled={tablePage <= 1}
                onClick={() => setTablePage((page) => page - 1)}
                type="button"
              >
                Previous
              </button>
              <span>
                Page {tablePage} of {Math.max(1, Math.ceil((records?.total ?? 0) / 25))}
              </span>
              <button
                className="small-action"
                disabled={!records || tablePage * 25 >= records.total}
                onClick={() => setTablePage((page) => page + 1)}
                type="button"
              >
                Next
              </button>
            </div>
          </section>
          <section className="panel technical-guide">
            <div className="section-heading">
              <div>
                <p className="eyebrow">Reading the data explorer</p>
                <h3>Chart and statistic guide</h3>
              </div>
            </div>
            <div className="technical-grid">
              <article className="technical-item">
                <h4>
                  <i className="technical-swatch blue" />
                  Histogram
                </h4>
                <p>
                  Blue bars group observed feature values into ranges (bins). Bar height is
                  probability density, not raw record count, so its total area is approximately 1
                  and can be compared with the overlaid density curves.
                </p>
              </article>
              <article className="technical-item">
                <h4>
                  <i className="technical-swatch purple" />
                  KDE (kernel density estimate)
                </h4>
                <p>
                  The purple smooth curve estimates the data distribution by placing a small smooth
                  kernel around every observation. It is a non-parametric view of shape; bumps,
                  skew, or multiple peaks can appear without assuming a named distribution.
                </p>
              </article>
              <article className="technical-item">
                <h4>
                  <i className="technical-swatch orange" />
                  Gaussian reference
                </h4>
                <p>
                  The dashed orange curve is a normal-distribution reference fitted using that
                  feature’s mean and standard deviation. It helps compare the observed shape to a
                  bell curve; it does not assert that the data is Gaussian or alter the GA.
                </p>
              </article>
              <article className="technical-item">
                <h4>Pearson correlation heatmap</h4>
                <p>
                  Each cell is Pearson’s r for a pair of input features in the selected partition.
                  Signed mode ranges from −1 (strong inverse linear association) through 0 to +1
                  (strong positive association). Absolute mode shows |r| from 0 to 1 without
                  direction. Correlation is not causation.
                </p>
              </article>
              <article className="technical-item">
                <h4>Target relevance and CG-GA redundancy</h4>
                <p>
                  Target relevance is |Pearson r| between one feature and Target. Feature-feature
                  correlation is the basis for CG-GA redundancy: selected features with strong
                  mutual correlation provide overlapping linear information, so CG-GA considers that
                  when adding or removing inputs.
                </p>
              </article>
              <article className="technical-item">
                <h4>Scatter plot and linear trend</h4>
                <p>
                  Each dot is one row’s feature value against its Target value. The optional orange
                  line is the least-squares linear trend, summarizing direction and approximate
                  linear change. The trend is descriptive and is not the model used by the genetic
                  search.
                </p>
              </article>
              <article className="technical-item">
                <h4>Mean, standard deviation, quartiles, skewness, kurtosis</h4>
                <p>
                  Mean is the arithmetic center; standard deviation measures spread around it; Q1
                  and Q3 are the 25th and 75th percentiles. Skewness describes asymmetry. Excess
                  kurtosis describes tail weight relative to a normal distribution (normal reference
                  is 0).
                </p>
              </article>
              <article className="technical-item">
                <h4>Partitions and index column</h4>
                <p>
                  Development partition is the fixed 80% training split used for GA fitness and
                  algorithm-related correlations. The 20% held-out test partition is kept out of
                  optimization. Full-dataset mode is exploratory only. Unnamed: 0 is retained for
                  raw-record traceability but excluded from feature statistics and correlations.
                </p>
              </article>
            </div>
          </section>
        </>
      )}
    </main>
  )
}
