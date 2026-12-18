"""Deterministic Dijkstra routing over a validated city map."""

import networkx as nx

from quakecoord.simulator.base import Model
from quakecoord.simulator.city_map import CityMap, RoadStatus


class Route(Model):
    """A route includes its origin and destination."""

    nodes: list[str]
    travel_time: int


def find_route(city: CityMap, source: str, target: str) -> Route | None:
    """Find an open shortest route with stable node/edge insertion order."""
    if source not in city.nodes or target not in city.nodes:
        return None
    graph = nx.Graph()
    graph.add_nodes_from(sorted(city.nodes))
    for road in sorted(city.roads, key=lambda r: r.key):
        if road.status != RoadStatus.BLOCKED:
            graph.add_edge(*road.key, weight=road.effective_time)
    try:
        cost, nodes = nx.single_source_dijkstra(graph, source, target)
    except nx.NetworkXNoPath:
        return None
    return Route(nodes=nodes, travel_time=int(cost))
