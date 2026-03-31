import streamlit as st
import requests
import os
import time
import tempfile

# ── Configuration ──────────────────────────────────────────
API_BASE = "http://localhost:8000"

st.set_page_config(
    page_title="Hybrid RAG + Knowledge Graph",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS for Premium Look ──────────────────────────────
st.markdown("""
<style>
    .stApp {
        background-color: #0e1117;
        color: #e0e0e0;
    }
    [data-testid="stSidebar"] {
        background-color: #161b22;
        border-right: 1px solid #30363d;
    }
    .main-header {
        font-family: 'Inter', sans-serif;
        font-weight: 800;
        background: linear-gradient(90deg, #58a6ff, #bc8cff);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-size: 3rem;
        margin-bottom: 0.5rem;
    }
    .stChatMessage {
        border-radius: 15px;
        padding: 1rem;
        margin-bottom: 1rem;
    }
    .source-tag {
        font-size: 0.75rem;
        font-weight: 700;
        padding: 2px 8px;
        border-radius: 10px;
        text-transform: uppercase;
        margin-bottom: 5px;
        display: inline-block;
    }
    .source-graph {
        background-color: rgba(88, 166, 255, 0.2);
        color: #58a6ff;
        border: 1px solid #58a6ff;
    }
    .source-docs {
        background-color: rgba(63, 185, 80, 0.2);
        color: #3fb950;
        border: 1px solid #3fb950;
    }
    .confidence-badge {
        font-size: 0.65rem;
        color: #8b949e;
        margin-left: 10px;
    }
    .vdb-card {
        background: #161b22;
        border: 1px solid #30363d;
        border-radius: 8px;
        padding: 0.75rem 1rem;
        margin-bottom: 0.5rem;
    }
</style>
""", unsafe_allow_html=True)

# ── Session State ───────────────────────────────────────────
if "messages" not in st.session_state:
    st.session_state.messages = []
if "vector_docs" not in st.session_state:
    st.session_state.vector_docs = None
if "graph_data" not in st.session_state:
    st.session_state.graph_data = None

# ── Sidebar ────────────────────────────────────────────────
with st.sidebar:
    st.markdown("### ⚙️ Control Panel")

    # Mode Selector
    mode_label = st.selectbox(
        "Query Mode",
        ["🤖 Auto-Route (Smart)", "📊 Knowledge Graph Only", "📄 Documents Only"],
        help="Auto-Route uses LLM to decide the best source. Manual modes bypass routing.",
    )
    mode_map = {
        "🤖 Auto-Route (Smart)": "auto",
        "📊 Knowledge Graph Only": "graph",
        "📄 Documents Only": "rag",
    }
    selected_mode = mode_map[mode_label]

    st.divider()

    # File Upload
    st.markdown("### 📤 Ingest Documents")
    uploaded_file = st.file_uploader("Upload PDF, DOCX, or TXT", type=["pdf", "docx", "txt"])
    if uploaded_file:
        if st.button("🚀 Process & Ingest"):
            with st.spinner("Ingesting document..."):
                files = {"file": (uploaded_file.name, uploaded_file.getvalue())}
                try:
                    res = requests.post(f"{API_BASE}/ingest", files=files)
                    if res.status_code == 200:
                        st.success(f"Successfully ingested {res.json()['chunks']} chunks!")
                        # Clear cached vector docs so the inspector refreshes
                        st.session_state.vector_docs = None
                        time.sleep(2)
                        st.rerun()
                    else:
                        st.error(f"Ingestion failed: {res.text}")
                except Exception as e:
                    st.error(f"Error: {e}")

    st.divider()

    # Sync Graph
    st.markdown("### 🔄 Knowledge Graph")
    if st.button("Sync from PostgreSQL"):
        with st.spinner("Synchronizing data..."):
            try:
                res = requests.post(f"{API_BASE}/sync-graph")
                if res.status_code == 200:
                    data = res.json()
                    st.success(
                        f"Sync complete!\n"
                        f"Synced: {data.get('employees', 0)} employees, "
                        f"{data.get('departments', 0)} depts."
                    )
                    # Force graph data refresh
                    st.session_state.graph_data = None
                else:
                    st.error(f"Sync failed: {res.text}")
            except Exception as e:
                st.error(f"Error: {e}")

    st.divider()

    # ══════════════════════════════════════════════════════
    #  FEATURE 3 — 📊 Vector DB Inspector
    # ══════════════════════════════════════════════════════
    st.markdown("### 📊 Vector DB Inspector")
    st.caption("Inspect what's actually stored in Qdrant.")

    col_load, col_clean = st.columns(2)
    with col_load:
        if st.button("🔍 Load Data", key="vdb_load"):
            with st.spinner("Fetching vector data…"):
                try:
                    res = requests.get(f"{API_BASE}/vector-documents", timeout=30)
                    if res.status_code == 200:
                        st.session_state.vector_docs = res.json().get("documents", [])
                    else:
                        st.error(f"Error: {res.text}")
                except Exception as e:
                    st.error(f"Connection error: {e}")

    with col_clean:
        if st.button("🧹 Cleanup", key="vdb_cleanup", help="Remove orphaned vectors for deleted files"):
            with st.spinner("Cleaning up orphans…"):
                try:
                    res = requests.post(f"{API_BASE}/cleanup-orphans", timeout=30)
                    if res.status_code == 200:
                        data = res.json()
                        n = data.get("total_removed", 0)
                        if n:
                            st.success(f"Removed {n} orphaned source(s).")
                        else:
                            st.info("No orphans found — vector DB is clean ✔")
                        # Refresh the panel
                        st.session_state.vector_docs = None
                    else:
                        st.error(f"Cleanup failed: {res.text}")
                except Exception as e:
                    st.error(f"Connection error: {e}")

    # ── Show vector docs if loaded ─────────────────────────
    if st.session_state.vector_docs is not None:
        docs = st.session_state.vector_docs
        if not docs:
            st.info("Vector DB is empty.")
        else:
            st.caption(f"**{len(docs)} source(s)** found in Qdrant:")
            for doc in docs:
                src = doc.get("source", "unknown")
                chunks = doc.get("chunks", 0)
                samples = doc.get("samples", [])
                with st.expander(f"📄 `{src}`  —  **{chunks}** chunk(s)"):
                    if samples:
                        for i, s in enumerate(samples, 1):
                            st.markdown(f"*Chunk {i}:* {s}")
                    else:
                        st.caption("No text preview available.")


# ══════════════════════════════════════════════════════════════
#  MAIN AREA — Header + Chat
# ══════════════════════════════════════════════════════════════
st.markdown('<div class="main-header">Hybrid AI Assistant</div>', unsafe_allow_html=True)
st.markdown("#### Knowledge Graph + RAG Intelligence")

# Display Chat History
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        if message["role"] == "assistant":
            # Display source tag
            src = message.get("source", "unknown").lower()
            conf = message.get("confidence", "low")
            
            if src == "graph":
                st.markdown(
                    f'<span class="source-tag source-graph">📊 Knowledge Graph</span>'
                    f'<span class="confidence-badge">Confidence: {conf.upper()}</span>',
                    unsafe_allow_html=True,
                )
            elif src == "rag" or src == "documents":
                st.markdown(
                    f'<span class="source-tag source-docs">📄 Documents (RAG)</span>'
                    f'<span class="confidence-badge">Confidence: {conf.upper()}</span>',
                    unsafe_allow_html=True,
                )
            elif src == "pager":
                st.markdown(
                    f'<span class="source-tag" style="background-color: rgba(245, 158, 11, 0.2); color: #f59e0b; border: 1px solid #f59e0b;">🔎 Pager Search</span>'
                    f'<span class="confidence-badge">Confidence: {conf.upper()}</span>',
                    unsafe_allow_html=True,
                )
        st.markdown(message["content"])
        if message.get("sources"):
            with st.expander("View Reference Sources"):
                for s in message["sources"]:
                    st.info(s)

# Chat Input
if prompt := st.chat_input("Ask me about employees, projects, or uploaded documents..."):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            try:
                params = {"q": prompt, "mode": selected_mode}
                res = requests.get(f"{API_BASE}/query", params=params)
                if res.status_code == 200:
                    data = res.json()
                    answer = data.get("answer", "No answer returned.")
                    source = data.get("source", "unknown")
                    sources = data.get("sources", [])
                    confidence = data.get("confidence", "low")

                    if source == "graph":
                        st.markdown(
                            f'<span class="source-tag source-graph">📊 Knowledge Graph</span>'
                            f'<span class="confidence-badge">Confidence: {confidence.upper()}</span>',
                            unsafe_allow_html=True,
                        )
                    elif source == "rag" or source == "documents":
                        st.markdown(
                            f'<span class="source-tag source-docs">📄 Documents (RAG)</span>'
                            f'<span class="confidence-badge">Confidence: {confidence.upper()}</span>',
                            unsafe_allow_html=True,
                        )
                    elif source == "pager":
                        st.markdown(
                            f'<span class="source-tag" style="background-color: rgba(245, 158, 11, 0.2); color: #f59e0b; border: 1px solid #f59e0b;">🔎 Pager Search</span>'
                            f'<span class="confidence-badge">Confidence: {confidence.upper()}</span>',
                            unsafe_allow_html=True,
                        )

                    st.markdown(answer)
                    if sources:
                        with st.expander("View Reference Sources"):
                            for s in sources:
                                st.info(s)

                    st.session_state.messages.append({
                        "role": "assistant",
                        "content": answer,
                        "source": source,
                        "sources": sources,
                        "confidence": confidence,
                    })
                else:
                    st.error(f"API Error: {res.text}")
            except Exception as e:
                st.error(f"Connection failed: {e}")


# ══════════════════════════════════════════════════════════════
#  FEATURE 4 — 🧠 Knowledge Graph Viewer
# ══════════════════════════════════════════════════════════════
st.divider()
st.markdown("## 🧠 Knowledge Graph Viewer")
st.caption("Interactive visualization of your Neo4j knowledge graph.")

# ── Controls row ───────────────────────────────────────────
ctrl_col1, ctrl_col2, ctrl_col3 = st.columns([2, 3, 2])

with ctrl_col1:
    if st.button("🔄 Refresh Graph", key="graph_refresh"):
        with st.spinner("Loading graph data…"):
            try:
                res = requests.get(f"{API_BASE}/graph-data", timeout=30)
                if res.status_code == 200:
                    st.session_state.graph_data = res.json()
                else:
                    st.error(f"Failed to load graph: {res.text}")
            except Exception as e:
                st.error(f"Connection error: {e}")

with ctrl_col2:
    search_term = st.text_input(
        "🔎 Search / highlight node",
        placeholder="Type a name…",
        key="graph_search",
        label_visibility="collapsed",
    )

with ctrl_col3:
    # Explicitly default to "All" (index 0)
    node_filter = st.selectbox(
        "Filter by type",
        ["All", "Employee", "Department", "Project", "Skill", "Role", "Location"],
        index=0,
        key="graph_filter",
        label_visibility="collapsed",
    )

# ── Node color map ─────────────────────────────────────────
NODE_COLORS = {
    "Employee":   "#58a6ff",   # blue
    "Department": "#3fb950",   # green
    "Project":    "#e3b341",   # orange
    "Skill":      "#bc8cff",   # purple
    "Role":       "#f0883e",   # coral
    "Location":   "#d2a8ff",   # lavender
}
DEFAULT_COLOR = "#8b949e"      # grey for unknown node types

# ── Render PyVis graph ─────────────────────────────────────
graph_data = st.session_state.graph_data

if graph_data is None:
    st.info("Click **🔄 Refresh Graph** to load the knowledge graph.", icon="ℹ️")
else:
    nodes = graph_data.get("nodes", [])
    edges = graph_data.get("edges", [])

    if not nodes:
        st.warning("The knowledge graph is empty. Try syncing data from PostgreSQL first.")
    else:
        # ── Apply node-type filter ──────────────────────────
        if node_filter != "All":
            kept_ids = {n["id"] for n in nodes if n.get("label") == node_filter}
            # Also keep nodes connected to kept nodes via edges
            connected = set()
            for e in edges:
                if e["source"] in kept_ids or e["target"] in kept_ids:
                    connected.add(e["source"])
                    connected.add(e["target"])
            kept_ids |= connected
            nodes = [n for n in nodes if n["id"] in kept_ids]
            edges = [e for e in edges if e["source"] in kept_ids and e["target"] in kept_ids]

        # ── Build PyVis network ─────────────────────────────
        try:
            from pyvis.network import Network
        except ImportError:
            st.error(
                "PyVis is not installed. Run: `pip install pyvis` and restart the app."
            )
            st.stop()

        net = Network(
            height="620px",
            width="100%",
            bgcolor="#0e1117",
            font_color="white",
            directed=True,
        )
        net.set_options("""
        {
          "physics": {
            "enabled": true,
            "stabilization": { "iterations": 100 }
          },
          "edges": {
            "smooth": { "type": "dynamic" },
            "arrows": { "to": { "enabled": true, "scaleFactor": 0.7 } },
            "font": { "size": 10, "color": "#8b949e" }
          },
          "nodes": {
            "shape": "dot",
            "size": 18,
            "font": { "size": 14, "bold": true }
          },
          "interaction": {
            "hover": true,
            "tooltipDelay": 200,
            "zoomView": true,
            "dragView": true
          }
        }
        """)

        search_lower = search_term.strip().lower()

        # Track which IDs were actually added so we can guard add_edge below.
        # PyVis raises AssertionError if an edge references an unregistered node
        # (can happen when LIMIT 200 cuts off some nodes or after type filtering).
        added_node_ids: set = set()

        for node in nodes:
            nid   = node["id"]
            # Skip any duplicates that might exist in the API response
            if nid in added_node_ids:
                continue
            label = node.get("label", "Node")
            name  = node.get("name", str(nid))
            color = NODE_COLORS.get(label, DEFAULT_COLOR)

            # Build tooltip from all node properties
            props = {k: v for k, v in node.items() if k not in ("id", "label", "name")}
            tooltip = f"<b>{label}</b>: {name}"
            if props:
                tooltip += "<br>" + "<br>".join(f"{k}: {v}" for k, v in props.items())

            # Highlight searched node with gold border
            border_width = 1
            border_color = color
            if search_lower and search_lower in name.lower():
                border_width = 4
                border_color = "#ffd700"
                color = "#ffd700"

            net.add_node(
                nid,
                label=name,
                color={"background": color, "border": border_color},
                title=tooltip,
                borderWidth=border_width,
                group=label,
            )
            added_node_ids.add(nid)

        for edge in edges:
            src = edge["source"]
            tgt = edge["target"]
            # Only add edge if BOTH endpoints were registered — prevents AssertionError
            if src in added_node_ids and tgt in added_node_ids:
                net.add_edge(
                    src,
                    tgt,
                    label=edge.get("label", ""),
                    color="#444c56",
                )

        # ── Save and embed HTML ─────────────────────────────
        with tempfile.NamedTemporaryFile(
            suffix=".html", delete=False, mode="w", encoding="utf-8"
        ) as f:
            tmp_path = f.name

        net.save_graph(tmp_path)
        with open(tmp_path, "r", encoding="utf-8") as f:
            html_content = f.read()
        os.unlink(tmp_path)   # clean up temp file

        # Summary metrics above the graph
        mcol1, mcol2, mcol3 = st.columns(3)
        mcol1.metric("Nodes", len(nodes))
        mcol2.metric("Edges", len(edges))
        mcol3.metric("Filter", node_filter)

        st.components.v1.html(html_content, height=640, scrolling=False)

        # ── Legend ──────────────────────────────────────────
        st.markdown(
            " &nbsp;&nbsp; ".join(
                f'<span style="color:{c};font-weight:700;">● {lbl}</span>'
                for lbl, c in NODE_COLORS.items()
            ),
            unsafe_allow_html=True,
        )
