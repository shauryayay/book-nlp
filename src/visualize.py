"""
Graph visualization using PyVis.

PyVis generates interactive HTML-based force-directed graphs using vis.js
under the hood. We convert a networkx Graph into a PyVis network and render
it as an HTML string that Streamlit can embed via st.components.v1.html().
"""

import networkx as nx
from pyvis.network import Network


def create_character_graph_html(
    G: nx.Graph,
    mention_counts: dict[str, int],
    height: str = "600px",
    width: str = "100%",
) -> str:
    """
    Convert a networkx character graph into an interactive HTML visualization.

    Node size is proportional to mention count.
    Edge thickness is proportional to co-occurrence weight.
    Colors are assigned based on community detection (if available).

    Args:
        G: networkx Graph with weighted edges
        mention_counts: {character_name: mention_count}
        height: CSS height of the graph container
        width: CSS width of the graph container

    Returns:
        HTML string containing the interactive graph
    """
    if len(G.nodes()) == 0:
        return "<p>No character relationships found.</p>"

    net = Network(
        height=height,
        width=width,
        bgcolor="#0e1117",
        font_color="white",
        directed=False,
    )

    net.barnes_hut(
        gravity=-3000,
        central_gravity=0.3,
        spring_length=200,
        spring_strength=0.05,
    )

    max_mentions = max(mention_counts.values()) if mention_counts else 1
    colors = _assign_community_colors(G)

    for node in G.nodes():
        mentions = mention_counts.get(node, 1)
        size = 15 + (mentions / max_mentions) * 45
        color = colors.get(node, "#6366f1")
        net.add_node(
            node,
            label=node,
            size=size,
            color=color,
            title=f"{node}\nMentions: {mentions}",
            font={"size": 14, "color": "white"},
        )

    max_weight = max(
        (d.get("weight", 1) for _, _, d in G.edges(data=True)),
        default=1,
    )

    for source, target, data in G.edges(data=True):
        weight = data.get("weight", 1)
        width = 1 + (weight / max_weight) * 8
        net.add_edge(
            source,
            target,
            value=width,
            title=f"Co-occurrences: {weight}",
            color={"color": "#4b5563", "highlight": "#818cf8"},
        )

    net.set_options("""
    {
        "interaction": {
            "hover": true,
            "tooltipDelay": 100,
            "zoomView": true
        },
        "physics": {
            "stabilization": {
                "iterations": 100
            }
        }
    }
    """)

    return net.generate_html()


def _assign_community_colors(G: nx.Graph) -> dict[str, str]:
    """
    Assign colors to nodes based on community detection.

    Uses greedy modularity optimization to find communities,
    then assigns a color from a palette to each community.
    """
    palette = [
        "#6366f1",  # indigo
        "#f43f5e",  # rose
        "#10b981",  # emerald
        "#f59e0b",  # amber
        "#3b82f6",  # blue
        "#8b5cf6",  # violet
        "#ec4899",  # pink
        "#14b8a6",  # teal
        "#ef4444",  # red
        "#22c55e",  # green
    ]

    if len(G.nodes()) < 2:
        return {node: palette[0] for node in G.nodes()}

    try:
        communities = nx.community.greedy_modularity_communities(G)
        color_map = {}
        for i, community in enumerate(communities):
            color = palette[i % len(palette)]
            for node in community:
                color_map[node] = color
        return color_map
    except Exception:
        return {node: palette[0] for node in G.nodes()}
