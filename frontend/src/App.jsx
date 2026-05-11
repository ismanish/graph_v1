import { useState, useEffect, useRef, useCallback, useMemo } from 'react';
import ForceGraph2D from 'react-force-graph-2d';

const API = 'http://localhost:8000/api';

// ── Color maps ──────────────────────────────────────────────
const LABEL_COLORS = {
  Portfolio: '#6366f1', Deal: '#3b82f6',
  Appraisal: '#2563eb', Lease: '#0ea5e9', OM: '#06b6d4',
  'Operating_Statement': '#0891b2', 'Lease_(AMAZON)': '#0ea5e9',
  'Lease_(DHL)': '#0284c7', 'Lease_(FEDEX)': '#0369a1',
  Party: '#ef4444', Property: '#22c55e', Amount: '#f59e0b',
  LeaseTerm: '#a855f7', Date: '#14b8a6', Obligation: '#78716c',
  Valuation: '#eab308', Insurance: '#06b6d4', Zoning: '#6b7280',
  RentEscalation: '#f97316', Condition: '#64748b',
};
const DEFAULT_COLOR = '#64748b';
const VECTOR_COLOR = '#ff6d00';
const EXPANDED_COLOR = '#60a5fa';

// Simple markdown: **bold** and newlines
function renderMarkdown(text) {
  const html = text
    .replace(/\*\*(.+?)\*\*/g, '<strong>$1</strong>')
    .replace(/\n/g, '<br/>');
  return { __html: html };
}

function getColor(node, vectorIds, expandedIds) {
  if (vectorIds && vectorIds.has(node.id)) return VECTOR_COLOR;
  if (expandedIds && expandedIds.has(node.id)) return EXPANDED_COLOR;
  return LABEL_COLORS[node.label] || DEFAULT_COLOR;
}

function getSize(node, vectorIds) {
  if (node.nodeType === 'taxonomy') return 7;
  if (vectorIds && vectorIds.has(node.id)) return 5;
  return 3;
}

// ── App ─────────────────────────────────────────────────────
export default function App() {
  const [fullGraph, setFullGraph] = useState({ nodes: [], links: [] });
  const [queryResult, setQueryResult] = useState(null); // {vectorIds, expandedIds, edges, answer}
  const [messages, setMessages] = useState([]);
  const [input, setInput] = useState('');
  const [loading, setLoading] = useState(false);
  const [hoveredNode, setHoveredNode] = useState(null);
  const [mousePos, setMousePos] = useState({ x: 0, y: 0 });
  const graphRef = useRef();
  const chatEndRef = useRef();
  const containerRef = useRef();
  const [dims, setDims] = useState({ w: 800, h: 400 });
  const [totalCounts, setTotalCounts] = useState({ nodes: 0, edges: 0 });

  // Measure graph panel
  useEffect(() => {
    const el = containerRef.current;
    if (!el) return;
    const ro = new ResizeObserver(([e]) => {
      setDims({ w: e.contentRect.width, h: e.contentRect.height });
    });
    ro.observe(el);
    return () => ro.disconnect();
  }, []);

  // Fetch full graph on mount
  useEffect(() => {
    fetch(`${API}/graph`)
      .then(r => r.json())
      .then(data => {
        const nodes = data.nodes.map(n => ({
          id: n.id, name: n.name, label: n.label,
          nodeType: n.node_type, summary: n.summary, chapter: n.chapter,
        }));
        const links = data.edges.map(e => ({
          source: e.source, target: e.target,
          relationType: e.relation_type, summary: e.summary,
        }));
        setFullGraph({ nodes, links });
        setTotalCounts({ nodes: data.total_nodes || 0, edges: data.total_edges || 0 });
      })
      .catch(err => console.error('Graph fetch failed:', err));
  }, []);

  // Scroll chat to bottom
  useEffect(() => { chatEndRef.current?.scrollIntoView({ behavior: 'smooth' }); }, [messages]);

  // Build display graph
  const displayGraph = useMemo(() => {
    if (!queryResult) return fullGraph;

    const allIds = new Set([...queryResult.vectorIds, ...queryResult.expandedIds]);
    const nodes = [];
    const nodeIdSet = new Set();

    // Always include taxonomy nodes (structural backbone)
    for (const n of fullGraph.nodes) {
      if (n.nodeType === 'taxonomy') { nodes.push(n); nodeIdSet.add(n.id); }
    }
    // Ontology nodes from full graph that match query
    for (const n of fullGraph.nodes) {
      if (allIds.has(n.id) && !nodeIdSet.has(n.id)) { nodes.push(n); nodeIdSet.add(n.id); }
    }
    // Ontology nodes from query result that aren't in full graph
    for (const n of (queryResult.allNodes || [])) {
      if (!nodeIdSet.has(n.id) && allIds.has(n.id)) {
        nodes.push(n);
        nodeIdSet.add(n.id);
      }
    }

    // Query edges (ontology-ontology)
    const queryLinks = queryResult.edges
      .filter(e => {
        const sid = typeof e.source === 'object' ? e.source.id : e.source;
        const tid = typeof e.target === 'object' ? e.target.id : e.target;
        return nodeIdSet.has(sid) && nodeIdSet.has(tid);
      })
      .map(e => ({
        source: typeof e.source === 'object' ? e.source.id : e.source,
        target: typeof e.target === 'object' ? e.target.id : e.target,
        relationType: e.relationType || e.relation_type,
        summary: e.summary,
      }));

    // Taxonomy edges from fullGraph (IS_PART_OF + INVOLVES) connecting to displayed nodes
    const taxLinks = fullGraph.links
      .filter(e => {
        const sid = typeof e.source === 'object' ? e.source.id : e.source;
        const tid = typeof e.target === 'object' ? e.target.id : e.target;
        return nodeIdSet.has(sid) && nodeIdSet.has(tid);
      })
      .map(e => ({
        source: typeof e.source === 'object' ? e.source.id : e.source,
        target: typeof e.target === 'object' ? e.target.id : e.target,
        relationType: e.relationType,
        summary: e.summary,
      }));

    return { nodes, links: [...queryLinks, ...taxLinks] };
  }, [fullGraph, queryResult]);

  // Derived sets for coloring
  const vectorIds = queryResult?.vectorIds || null;
  const expandedIds = queryResult?.expandedIds || null;

  // Ask question
  const handleAsk = useCallback(async () => {
    const q = input.trim();
    if (!q || loading) return;
    setInput('');
    setMessages(prev => [...prev, { role: 'user', content: q }]);
    setLoading(true);

    try {
      const res = await fetch(`${API}/ask`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ question: q }),
      });
      const data = await res.json();

      const vIds = new Set(data.vector_nodes.map(n => n.id));
      const eIds = new Set(data.expanded_nodes.map(n => n.id));

      // Build all nodes list for the subgraph
      const allNodes = [
        ...data.vector_nodes.map(n => ({
          id: n.id, name: n.name, label: n.label,
          nodeType: n.node_type, summary: n.summary, chapter: n.chapter,
        })),
        ...data.expanded_nodes.map(n => ({
          id: n.id, name: n.name, label: n.label,
          nodeType: n.node_type, summary: n.summary, chapter: n.chapter,
        })),
      ];

      const edges = data.edges.map(e => ({
        source: e.source, target: e.target,
        relationType: e.relation_type, summary: e.summary,
      }));

      setQueryResult({ vectorIds: vIds, expandedIds: eIds, edges, allNodes });
      setMessages(prev => [...prev, { role: 'assistant', content: data.answer }]);

      // Zoom to fit after render
      setTimeout(() => graphRef.current?.zoomToFit(400, 40), 300);
    } catch (err) {
      setMessages(prev => [...prev, { role: 'assistant', content: 'Error: ' + err.message }]);
    } finally {
      setLoading(false);
    }
  }, [input, loading]);

  const resetView = () => {
    setQueryResult(null);
    setTimeout(() => graphRef.current?.zoomToFit(400, 40), 300);
  };

  // Custom node rendering
  const paintNode = useCallback((node, ctx) => {
    const color = getColor(node, vectorIds, expandedIds);
    const size = getSize(node, vectorIds);

    // Outer glow
    ctx.beginPath();
    ctx.arc(node.x, node.y, size + 2, 0, 2 * Math.PI);
    ctx.fillStyle = color + '30';
    ctx.fill();

    // Node circle
    ctx.beginPath();
    ctx.arc(node.x, node.y, size, 0, 2 * Math.PI);
    ctx.fillStyle = color;
    ctx.fill();

    if (vectorIds && vectorIds.has(node.id)) {
      ctx.strokeStyle = '#fff';
      ctx.lineWidth = 1.2;
      ctx.stroke();
    }

    // Label
    const label = node.name.length > 22 ? node.name.slice(0, 20) + '...' : node.name;
    ctx.font = `${node.nodeType === 'taxonomy' ? 'bold 3.5px' : '2.5px'} Inter, sans-serif`;
    ctx.textAlign = 'center';
    ctx.fillStyle = '#c0c4d0';
    ctx.fillText(label, node.x, node.y + size + 4);
  }, [vectorIds, expandedIds]);

  const handleNodeHover = useCallback((node, prevNode) => {
    setHoveredNode(node || null);
  }, []);

  // Legend items
  const legendItems = queryResult
    ? [
        { color: VECTOR_COLOR, label: 'Vector search hit' },
        { color: EXPANDED_COLOR, label: '1-hop expanded' },
      ]
    : [
        { color: '#6366f1', label: 'Taxonomy' },
        { color: '#ef4444', label: 'Party' },
        { color: '#22c55e', label: 'Property' },
        { color: '#f59e0b', label: 'Amount' },
        { color: '#a855f7', label: 'Lease Term' },
        { color: '#eab308', label: 'Valuation' },
        { color: '#64748b', label: 'Other' },
      ];

  return (
    <div className="app" onMouseMove={e => setMousePos({ x: e.clientX, y: e.clientY })}>
      {/* ─── Header ─── */}
      <div className="app-header">
        <span className="header-dot" />
        <span>KG-RAG Explorer</span>
        <span className="header-sub">74 Amity Street</span>
      </div>

      {/* ─── Graph Panel ─── */}
      <div className="graph-panel" ref={containerRef}>
        <ForceGraph2D
          ref={graphRef}
          graphData={displayGraph}
          width={dims.w}
          height={dims.h}
          nodeCanvasObject={paintNode}
          nodePointerAreaPaint={(node, color, ctx) => {
            ctx.beginPath();
            ctx.arc(node.x, node.y, getSize(node, vectorIds) + 2, 0, 2 * Math.PI);
            ctx.fillStyle = color;
            ctx.fill();
          }}
          linkColor={() => '#4a5068'}
          linkWidth={link => queryResult ? 1.2 : 0.5}
          linkDirectionalArrowLength={3.5}
          linkDirectionalArrowRelPos={1}
          linkDirectionalArrowColor={() => '#6b7280'}
          linkCanvasObjectMode={() => 'after'}
          linkCanvasObject={(link, ctx) => {
            const start = link.source;
            const end = link.target;
            if (typeof start !== 'object' || typeof end !== 'object') return;
            const relType = link.relationType || '';
            if (!relType) return;
            const midX = (start.x + end.x) / 2;
            const midY = (start.y + end.y) / 2;
            const dx = end.x - start.x;
            const dy = end.y - start.y;
            const angle = Math.atan2(dy, dx);

            ctx.save();
            ctx.translate(midX, midY);
            ctx.rotate(angle > Math.PI / 2 || angle < -Math.PI / 2 ? angle + Math.PI : angle);

            const fontSize = queryResult ? 2.5 : 1.8;
            ctx.font = `${fontSize}px Inter, sans-serif`;
            ctx.textAlign = 'center';
            ctx.textBaseline = 'middle';

            // Background pill for readability
            const textWidth = ctx.measureText(relType).width;
            ctx.fillStyle = '#13151d';
            ctx.fillRect(-textWidth / 2 - 1, -fontSize / 2 - 0.5, textWidth + 2, fontSize + 1);

            ctx.fillStyle = queryResult ? '#a5b4fc' : '#6b7280';
            ctx.fillText(relType, 0, 0);
            ctx.restore();
          }}
          onNodeHover={handleNodeHover}
          cooldownTicks={80}
          d3AlphaDecay={0.04}
          d3VelocityDecay={0.35}
          backgroundColor="#13151d"
        />

        {/* Controls */}
        <div className="graph-controls">
          {queryResult && (
            <button onClick={resetView}>Show Full Graph</button>
          )}
          <button onClick={() => graphRef.current?.zoomToFit(400, 40)}>Fit View</button>
        </div>

        {/* Status */}
        <div className="graph-status">
          {queryResult
            ? `Showing ${displayGraph.nodes.length} nodes (${queryResult.vectorIds.size} vector + ${queryResult.expandedIds.size} expanded + taxonomy)`
            : `Showing ${displayGraph.nodes.length} of ${totalCounts.nodes.toLocaleString()} nodes · ${totalCounts.edges.toLocaleString()} total relations`}
        </div>

        {/* Legend */}
        <div className="graph-legend">
          <h4>{queryResult ? 'Query Results' : 'Node Types'}</h4>
          {legendItems.map(item => (
            <div className="legend-row" key={item.label}>
              <div className="legend-dot" style={{ background: item.color }} />
              <span>{item.label}</span>
            </div>
          ))}
        </div>

        {/* Tooltip */}
        {hoveredNode && (
          <div
            className="node-tooltip"
            style={{ left: mousePos.x + 14, top: mousePos.y - 20 }}
          >
            <h3>{hoveredNode.name}</h3>
            <div className="tt-label">{hoveredNode.label} {hoveredNode.chapter ? `| ${hoveredNode.chapter}` : ''}</div>
            {hoveredNode.summary && (
              <div className="tt-summary">{hoveredNode.summary.slice(0, 200)}{hoveredNode.summary.length > 200 ? '...' : ''}</div>
            )}
          </div>
        )}
      </div>

      {/* ─── Chat Panel ─── */}
      <div className="chat-panel">
        <div className="chat-messages">
          {messages.length === 0 && (
            <div style={{ color: '#555', fontSize: 13, textAlign: 'center', marginTop: 20 }}>
              Ask a question about the deal documents...
            </div>
          )}
          {messages.map((m, i) => (
            m.role === 'assistant'
              ? <div key={i} className={`msg ${m.role}`} dangerouslySetInnerHTML={renderMarkdown(m.content)} />
              : <div key={i} className={`msg ${m.role}`}>{m.content}</div>
          ))}
          {loading && (
            <div className="msg assistant">
              <span className="loading-dot">Searching knowledge graph...</span>
            </div>
          )}
          <div ref={chatEndRef} />
        </div>
        <div className="chat-input-row">
          <input
            value={input}
            onChange={e => setInput(e.target.value)}
            onKeyDown={e => e.key === 'Enter' && handleAsk()}
            placeholder="Ask about 74 Amity Street..."
            disabled={loading}
          />
          <button onClick={handleAsk} disabled={loading || !input.trim()}>
            Ask
          </button>
        </div>
      </div>
    </div>
  );
}
