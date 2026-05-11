# Frontend Guide — KG-RAG Explorer UI

## Overview

A single-page React app that visualizes the knowledge graph and provides a chat interface for Q&A. Built with Vite + React + react-force-graph-2d.

## File Structure

```
frontend/
├── index.html           # HTML entry point (mounts #root)
├── vite.config.js       # Vite config (React plugin)
├── package.json         # Dependencies
└── src/
    ├── main.jsx         # React entry — renders <App /> into #root
    ├── App.jsx          # Entire application (single component)
    └── index.css        # All styles (dark theme)
```

---

## File-by-File Breakdown

### `package.json` — Dependencies

```json
{
  "dependencies": {
    "react": "^19.2.4",
    "react-dom": "^19.2.4",
    "react-force-graph-2d": "^1.29.1"
  }
}
```

Only 3 runtime dependencies:
- **react / react-dom** — UI framework
- **react-force-graph-2d** — D3-force based graph visualization on HTML5 Canvas

Dev dependencies are Vite, ESLint, and React plugins — standard scaffolding.

### `vite.config.js` — Build Configuration

```javascript
export default defineConfig({
  plugins: [react()],
})
```

Minimal config. Vite handles HMR, JSX transform, and dev server on port 5173.

### `src/main.jsx` — Entry Point

```javascript
createRoot(document.getElementById('root')).render(
  <StrictMode>
    <App />
  </StrictMode>,
)
```

Standard React 19 bootstrap. Mounts the `App` component into the `#root` div.

---

### `src/App.jsx` — The Application

This single file contains all the application logic. Here's what each section does:

#### Constants & Color Maps (lines 1-19)

```javascript
const API = 'http://localhost:8000/api';
```
Points to the FastAPI backend. Change this for production.

**LABEL_COLORS** — Maps node labels to colors for the full graph view:
```javascript
{
  Portfolio: '#6366f1',    // Indigo — the top-level portfolio
  Deal: '#3b82f6',         // Blue — "74 Amity Street" deal
  Party: '#ef4444',        // Red — Amazon, FedEx, DHL, Cushman & Wakefield
  Property: '#22c55e',     // Green — 74 Amity Street, Brooklyn Heights
  Amount: '#f59e0b',       // Amber — $434,480 rent, $1.9M appraised value
  LeaseTerm: '#a855f7',    // Purple — 15-year term, 20-year term
  Valuation: '#eab308',    // Yellow — Sales Comparison, Income Capitalization
  ...
}
```

**Query mode colors:**
```javascript
VECTOR_COLOR = '#ff6d00';  // Orange — nodes found by vector search
EXPANDED_COLOR = '#60a5fa'; // Blue — nodes found by 1-hop graph expansion
```

**Real example — node coloring in action:**
When you ask "What is Amazon's rent?":
- "Base Rent (Amazon)" → orange (vector hit, found by similarity search)
- "Rent Escalation Schedule" → orange (vector hit)
- "Amazon.com Services LLC" → blue (1-hop expanded from Base Rent via PAYS)
- "Lease Term (Years 1-5)" → blue (1-hop expanded from Base Rent via DEFINED_IN)

#### Helper Functions (lines 21-39)

**renderMarkdown(text)** — Converts `**bold**` in assistant messages to `<strong>` tags. This makes dollar amounts like **$434,480** render in blue bold (styled via CSS).

**getColor(node, vectorIds, expandedIds)** — Priority: vector hit (orange) > expanded (blue) > label color.

**getSize(node, vectorIds)** — Taxonomy nodes are largest (7px), vector hits medium (5px), others small (3px). This makes the Portfolio/Deal structure visually prominent.

#### State Management (lines 42-53)

| State | Type | Purpose |
|-------|------|---------|
| `fullGraph` | `{nodes, links}` | All 258 nodes + 338 edges from `/api/graph` |
| `queryResult` | `{vectorIds, expandedIds, edges, allNodes}` | Current Q&A subgraph (null = show full graph) |
| `messages` | `[{role, content}]` | Chat history |
| `input` | `string` | Current text in the input field |
| `loading` | `boolean` | True while waiting for `/api/ask` response |
| `hoveredNode` | `object \| null` | Node under cursor (for tooltip) |
| `dims` | `{w, h}` | Graph panel dimensions (updated by ResizeObserver) |

#### Data Fetching — Full Graph (lines 67-82)

On mount, fetches the initial graph:
```javascript
fetch(`${API}/graph`)
  .then(data => {
    const nodes = data.nodes.map(n => ({
      id: n.id, name: n.name, label: n.label,
      nodeType: n.node_type, summary: n.summary, chapter: n.chapter,
    }));
    // ...
    setFullGraph({ nodes, links });
  })
```

**Real data loaded:**
- 258 nodes: 8 taxonomy (Portfolio, Deal, Sections) + 250 ontology concepts
- 338 edges: IS_PART_OF (taxonomy) + PAYS, LEASES_TO, SELLS_FOR, etc. (ontology)

#### Display Graph Logic (lines 88-121)

The `displayGraph` memo decides what to render:

**No query active** → shows `fullGraph` (all 258 nodes)

**Query active** → builds a subgraph from `queryResult`:
```javascript
// Collect all relevant IDs (vector hits + expanded)
const allIds = new Set([...queryResult.vectorIds, ...queryResult.expandedIds]);

// Filter nodes from fullGraph that match, plus any from query that aren't in fullGraph
// Filter edges to only those connecting displayed nodes
```

**Real example — "What is Amazon's annual rent?":**
- fullGraph has 258 nodes → filters down to 38 nodes (10 vector + 28 expanded)
- Only edges between those 38 nodes are shown

#### Q&A Handler (lines 128-173)

```javascript
const handleAsk = useCallback(async () => {
  // 1. Add user message to chat
  setMessages(prev => [...prev, { role: 'user', content: q }]);

  // 2. POST to /api/ask
  const data = await fetch(`${API}/ask`, { body: JSON.stringify({ question: q }) });

  // 3. Build ID sets for coloring
  const vIds = new Set(data.vector_nodes.map(n => n.id));   // Orange nodes
  const eIds = new Set(data.expanded_nodes.map(n => n.id)); // Blue nodes

  // 4. Update graph + chat
  setQueryResult({ vectorIds: vIds, expandedIds: eIds, edges, allNodes });
  setMessages(prev => [...prev, { role: 'assistant', content: data.answer }]);

  // 5. Auto-zoom to fit the subgraph
  setTimeout(() => graphRef.current?.zoomToFit(400, 40), 300);
}, [input, loading]);
```

**Real interaction flow:**
1. User types "What is Amazon's annual rent?" → Enter
2. Chat shows user bubble (blue, right-aligned)
3. Loading spinner: "Searching knowledge graph..."
4. Backend returns 10 vector nodes + 28 expanded + answer
5. Graph animates from 258 nodes to 38-node subgraph
6. Answer appears in chat with bold amounts ($434,480, $80/SF)

#### Custom Node Rendering (lines 181-209)

Each node is hand-drawn on Canvas for full control:

```javascript
const paintNode = useCallback((node, ctx) => {
  // 1. Outer glow (transparent ring for depth)
  ctx.arc(node.x, node.y, size + 2, 0, 2 * Math.PI);
  ctx.fillStyle = color + '30';  // e.g. "#ef444430" = red at 19% opacity

  // 2. Solid circle
  ctx.arc(node.x, node.y, size, 0, 2 * Math.PI);
  ctx.fillStyle = color;

  // 3. White ring on vector hits (distinguishes from expanded)
  if (vectorIds?.has(node.id)) {
    ctx.strokeStyle = '#fff';
    ctx.stroke();
  }

  // 4. Text label below node
  ctx.fillText(label, node.x, node.y + size + 4);
}, [vectorIds, expandedIds]);
```

**Real rendering:**
- "74 Amity Street" (Property) → large green circle with glow + bold label (taxonomy, 7px)
- "Amazon.com Services LLC" (Party) → red circle (3px in full view, 5px if vector hit)
- "Base Rent (Amazon)" in query mode → orange circle with white ring + glow

#### Edge Label Rendering (lines 260-289)

Relationship types are drawn on edges:

```javascript
linkCanvasObject={(link, ctx) => {
  // Calculate midpoint and angle of the edge
  const midX = (start.x + end.x) / 2;
  const angle = Math.atan2(dy, dx);

  // Rotate text to follow edge direction
  ctx.rotate(angle);

  // Draw dark background pill for readability
  ctx.fillRect(...);

  // Draw relation type text
  ctx.fillText(relType, 0, 0);  // e.g. "PAYS", "LEASES_TO"
}}
```

**Font sizes:**
- Full graph: 1.8px (visible when zoomed in, doesn't clutter at full zoom)
- Query mode: 2.5px (fewer edges, so labels can be larger)

**Real edge labels visible when zoomed:**
- Amazon --`LEASES_TO`--> 74 Amity Street
- Base Rent --`PAYS`--> Amazon
- Zoning R6 --`RESTRICTS`--> Property Use
- FedEx Ground --`OBLIGATES`--> Environmental Compliance

#### Legend (lines 216-229)

Switches between two modes:

**Full graph mode** — shows node type colors:
```
NODE TYPES
● Taxonomy (indigo)
● Party (red)
● Property (green)
● Amount (amber)
● Lease Term (purple)
● Valuation (yellow)
● Other (gray)
```

**Query mode** — shows vector vs expanded:
```
QUERY RESULTS
● Vector search hit (orange)
● 1-hop expanded (blue)
```

#### Tooltip (lines 323-334)

Shows on node hover:
```
┌─────────────────────────────────────┐
│ Amazon.com Services LLC             │
│ Party | Lease | SECTION 1           │
│ Amazon is the tenant occupying      │
│ 5,431 SF at 74 Amity Street...     │
└─────────────────────────────────────┘
```

Data comes directly from Neo4j node properties (name, label, chapter, summary).

---

### `src/index.css` — Styling

Dark theme with three main layout sections:

#### Layout Structure
```
┌──────────────────────────────────┐
│ .app-header (36px)               │  "KG-RAG Explorer  74 Amity Street"
├──────────────────────────────────┤
│                                  │
│ .graph-panel (flex: 1)           │  Canvas graph + overlays
│   ├── .graph-controls (top-left) │  "Show Full Graph" button
│   ├── .graph-legend (top-right)  │  Color legend
│   ├── .graph-status (bottom-left)│  "258 nodes, 338 edges"
│   └── .node-tooltip (follows cursor)
│                                  │
├──────────────────────────────────┤
│ .chat-panel (320px)              │
│   ├── .chat-messages             │  Scrollable message list
│   │   ├── .msg.user              │  Blue bubble, right-aligned
│   │   └── .msg.assistant         │  Dark bubble, left-aligned
│   └── .chat-input-row            │  Input + Ask button
└──────────────────────────────────┘
```

#### Key Style Decisions

**Colors:**
- Background: `#0f1117` (near-black) / `#13151d` (graph panel) / `#1a1d27` (chat panel)
- Borders: `#2a2d3a` (subtle dark gray)
- Text: `#e2e4ea` (primary) / `#8b8fa3` (secondary) / `#c0c4d0` (labels)
- Bold in answers: `#93c5fd` (light blue) — makes dollar amounts stand out

**Graph overlays** use `position: absolute` + `z-index`:
- Legend: z-index 10, top-right, semi-transparent background
- Tooltip: z-index 20, follows cursor, blue border
- Status: z-index 10, bottom-left

**Chat bubbles:**
- User: `#2563eb` (blue), right-aligned, sharp bottom-right corner
- Assistant: `#23263a` (dark), left-aligned, sharp bottom-left corner

---

## How to Run

```bash
cd frontend
npm install          # First time only
npm run dev          # Starts on http://localhost:5173
```

Requires the backend running on port 8000 (see backend_guide.md).

---

## UI Interaction Summary

```
Page Load
    ↓
GET /api/graph → 258 nodes, 338 edges
    ↓
Full graph rendered with color-coded nodes
User can zoom, pan, hover for tooltips
    ↓
User types question → clicks Ask
    ↓
POST /api/ask → 10 vector + 28 expanded nodes + answer
    ↓
Graph filters to subgraph (orange = vector, blue = expanded)
Edge labels show relationship types (PAYS, LEASES_TO, etc.)
Answer appears in chat with bold figures
    ↓
"Show Full Graph" → resets to all 258 nodes
New question → replaces subgraph with new results
```
