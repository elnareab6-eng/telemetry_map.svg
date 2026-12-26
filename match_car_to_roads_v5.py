import json
import csv
import math
import struct
import heapq
from pathlib import Path

GAME = Path(r"D:\GAMES\Arizona Games Launcher\bin\arizona")
NODES_DIR = GAME / "data" / "Paths"
LOG_PATH = GAME / "moonloader" / "ArizonaAITaxi_telemetry.txt"
BASE = Path(__file__).resolve().parent

JSON_OUT = BASE / "matched_route_v5.json"
CSV_OUT = BASE / "matched_route_v5.csv"

RADIUS = 45.0
MAX_CANDIDATES = 24
MAX_SEGMENT_LENGTH = 100.0
UNMATCHED_COST = 24.0
UNMATCHED_TRANSITION_COST = 20.0
DIJKSTRA_LIMIT = 250.0


def distance(a, b):
    return math.dist(
        (a["x"], a["y"], a["z"]),
        (b["x"], b["y"], b["z"])
    )


def load_graph():
    nodes = {}
    area_data = {}

    print("Loading NODES files...")

    for area in range(64):
        path = NODES_DIR / f"NODES{area}.DAT"

        if not path.exists():
            continue

        data = path.read_bytes()

        if len(data) < 20:
            continue

        total, cars, peds, navi, links = struct.unpack_from(
            "<5I", data, 0
        )

        node_offset = 20
        link_offset = 20 + total * 28 + navi * 14

        if node_offset + total * 28 > len(data):
            raise RuntimeError(f"Invalid node table: {path}")

        if link_offset + links * 4 > len(data):
            raise RuntimeError(f"Invalid link table: {path}")

        area_data[area] = (data, link_offset, links)

        for i in range(min(cars, total)):
            off = node_offset + i * 28

            x, y, z = struct.unpack_from(
                "<hhh", data, off + 8
            )

            link_id = struct.unpack_from(
                "<H", data, off + 16
            )[0]

            flags = struct.unpack_from(
                "<I", data, off + 24
            )[0]

            nodes[(area, i)] = {
                "id": (area, i),
                "x": x / 8.0,
                "y": y / 8.0,
                "z": z / 8.0,
                "link_id": link_id,
                "count": flags & 0xF,
                "neighbors": []
            }

    total_links = 0
    missing_links = 0

    for node_id, node in nodes.items():
        area = node_id[0]

        if area not in area_data:
            continue

        data, link_offset, links_count = area_data[area]

        for k in range(node["count"]):
            link_index = node["link_id"] + k

            if link_index >= links_count:
                missing_links += 1
                continue

            target_area, target_node = struct.unpack_from(
                "<HH", data, link_offset + link_index * 4
            )

            target = (target_area, target_node)

            if target in nodes:
                node["neighbors"].append(target)
                total_links += 1
            else:
                missing_links += 1

    print(f"Car nodes: {len(nodes):,}")
    print(f"Directed links: {total_links:,}")
    print(f"Missing links: {missing_links:,}")

    return nodes


def build_segments(nodes):
    segments = []
    seen = set()
    graph = {node_id: {} for node_id in nodes}

    for source, node in nodes.items():
        for target in node["neighbors"]:
            edge = tuple(sorted((source, target)))

            if edge in seen:
                continue

            seen.add(edge)

            other = nodes[target]
            length = distance(node, other)

            if length < 0.5 or length > MAX_SEGMENT_LENGTH:
                continue

            segment = {
                "a_id": source,
                "b_id": target,
                "a": node,
                "b": other,
                "length": length,
                "key": edge
            }

            segments.append(segment)

            graph[source][target] = min(
                graph[source].get(target, float("inf")),
                length
            )

            graph[target][source] = min(
                graph[target].get(source, float("inf")),
                length
            )

    return segments, graph


def load_telemetry():
    if not LOG_PATH.exists():
        raise FileNotFoundError(
            f"Telemetry not found: {LOG_PATH}"
        )

    samples = []

    with LOG_PATH.open(
        "r", encoding="utf-8", errors="ignore"
    ) as f:
        for line in f:
            if not line.startswith("CAR "):
                continue

            try:
                parts = dict(
                    item.split("=")
                    for item in line.strip().split()[1:]
                )

                p = {
                    "x": float(parts["X"]),
                    "y": float(parts["Y"]),
                    "z": float(parts["Z"]),
                    "heading": float(parts.get("HEADING", 0))
                }

                if p["z"] < 500:
                    samples.append(p)

            except (ValueError, KeyError):
                continue

    filtered = []

    for p in samples:
        if not filtered or math.hypot(
            p["x"] - filtered[-1]["x"],
            p["y"] - filtered[-1]["y"]
        ) >= 2.0:
            filtered.append(p)

    return filtered


def project(point, a, b):
    vx = b["x"] - a["x"]
    vy = b["y"] - a["y"]
    vz = b["z"] - a["z"]

    denom = vx * vx + vy * vy

    if denom < 0.001:
        t = 0.0
    else:
        t = (
            (point["x"] - a["x"]) * vx +
            (point["y"] - a["y"]) * vy
        ) / denom

    t = max(0.0, min(1.0, t))

    projected = {
        "x": a["x"] + t * vx,
        "y": a["y"] + t * vy,
        "z": a["z"] + t * vz
    }

    error_xy = math.hypot(
        point["x"] - projected["x"],
        point["y"] - projected["y"]
    )

    dz = abs(point["z"] - projected["z"])

    return t, projected, error_xy, dz


def generate_candidates(samples, segments):
    all_candidates = []

    print("Generating road candidates...")

    for index, point in enumerate(samples):
        candidates = []

        for segment in segments:
            t, projected, error_xy, dz = project(
                point,
                segment["a"],
                segment["b"]
            )

            if error_xy > RADIUS or dz > 25.0:
                continue

            error_3d = math.hypot(error_xy, dz)

            candidates.append({
                "segment": segment,
                "t": t,
                "projected": projected,
                "error_xy": error_xy,
                "dz": dz,
                "error_3d": error_3d
            })

        candidates.sort(
            key=lambda c: c["error_3d"]
        )

        raw_count = len(candidates)
        retained = candidates[:MAX_CANDIDATES]

        for rank, candidate in enumerate(retained, start=1):
            candidate["candidate_rank"] = rank
            candidate["candidate_count_raw"] = raw_count
            candidate["candidate_count_retained"] = len(retained)

        all_candidates.append(retained)

        print(
            f"Sample {index + 1}/{len(samples)}: "
            f"{raw_count} found, {len(retained)} retained"
        )

    return all_candidates


def dijkstra_targets(graph, source, targets, limit):
    targets = set(targets)

    if not targets:
        return {}

    distances = {source: 0.0}
    queue = [(0.0, source)]
    found = set()

    while queue and found != targets:
        current_dist, current = heapq.heappop(queue)

        if current_dist != distances.get(current):
            continue

        if current_dist > limit:
            break

        if current in targets:
            found.add(current)

        for neighbor, weight in graph[current].items():
            new_dist = current_dist + weight

            if new_dist > limit:
                continue

            if new_dist < distances.get(
                neighbor, float("inf")
            ):
                distances[neighbor] = new_dist
                heapq.heappush(
                    queue,
                    (new_dist, neighbor)
                )

    return distances


def endpoint_offset(candidate, node_id):
    segment = candidate["segment"]
    t = candidate["t"]

    if node_id == segment["a_id"]:
        return t * segment["length"]

    if node_id == segment["b_id"]:
        return (1.0 - t) * segment["length"]

    return float("inf")


def network_distance(c1, c2, graph, direct):
    s1 = c1["segment"]
    s2 = c2["segment"]

    if s1["key"] == s2["key"]:
        return abs(c1["t"] - c2["t"]) * s1["length"]

    source_ids = (s1["a_id"], s1["b_id"])
    target_ids = (s2["a_id"], s2["b_id"])

    limit = min(
        500.0,
        max(DIJKSTRA_LIMIT, direct * 4.0 + 40.0)
    )

    best = float("inf")

    for source in source_ids:
        distances = dijkstra_targets(
            graph,
            source,
            target_ids,
            limit
        )

        start_cost = endpoint_offset(c1, source)

        for target in target_ids:
            middle = distances.get(target)

            if middle is None:
                continue

            end_cost = endpoint_offset(c2, target)

            total = start_cost + middle + end_cost

            if total < best:
                best = total

    if math.isinf(best):
        return None

    return best


def transition_cost(c1, c2, graph, direct):
    road = network_distance(
        c1, c2, graph, direct
    )

    if road is None:
        return 55.0, None

    maximum_reasonable = max(
        160.0,
        direct * 4.0 + 40.0
    )

    if road > maximum_reasonable:
        return (
            45.0 + (road - maximum_reasonable) * 0.2,
            road
        )

    mismatch = abs(road - direct)

    extra = max(
        0.0,
        road - direct * 1.8 - 20.0
    )

    cost = mismatch * 1.2 + extra * 0.25

    return cost, road


def unary_cost(candidate):
    if candidate is None:
        return UNMATCHED_COST

    return (
        candidate["error_xy"] * 1.3 +
        candidate["dz"] * 0.15
    )


def match_sequence(samples, candidates, graph):
    print("\nRunning sequence matching...")

    states = [
        candidates[i] + [None]
        for i in range(len(samples))
    ]

    dp = []
    parents = []

    first_costs = [
        unary_cost(state)
        for state in states[0]
    ]

    dp.append(first_costs)
    parents.append([None] * len(states[0]))

    transition_details = {}

    for i in range(1, len(samples)):
        previous_point = samples[i - 1]
        current_point = samples[i]

        direct = math.hypot(
            current_point["x"] - previous_point["x"],
            current_point["y"] - previous_point["y"]
        )

        current_costs = []
        current_parents = []

        previous_states = states[i - 1]
        current_states = states[i]

        for current_index, current_state in enumerate(
            current_states
        ):
            best_cost = float("inf")
            best_parent = None
            best_road = None

            for previous_index, previous_state in enumerate(
                previous_states
            ):
                if (
                    previous_state is None or
                    current_state is None
                ):
                    transition = (
                        UNMATCHED_TRANSITION_COST,
                        None
                    )
                else:
                    key = (i, previous_index, current_index)

                    if key not in transition_details:
                        transition_details[key] = transition_cost(
                            previous_state,
                            current_state,
                            graph,
                            direct
                        )

                    transition = transition_details[key]

                trans_cost, road = transition

                total = (
                    dp[i - 1][previous_index] +
                    trans_cost +
                    unary_cost(current_state)
                )

                if total < best_cost:
                    best_cost = total
                    best_parent = previous_index
                    best_road = road

            current_costs.append(best_cost)
            current_parents.append(best_parent)

        dp.append(current_costs)
        parents.append(current_parents)

        print(
            f"Sequence step {i}/{len(samples)-1} complete"
        )

    last_index = min(
        range(len(dp[-1])),
        key=lambda j: dp[-1][j]
    )

    selected = [None] * len(samples)
    selected_indices = [None] * len(samples)

    selected_indices[-1] = last_index
    selected[-1] = states[-1][last_index]

    for i in range(len(samples) - 1, 0, -1):
        parent = parents[i][selected_indices[i]]
        selected_indices[i - 1] = parent
        selected[i - 1] = states[i - 1][parent]

    transition_roads = [None] * len(samples)

    for i in range(1, len(samples)):
        previous_index = selected_indices[i - 1]
        current_index = selected_indices[i]

        if (
            selected[i - 1] is not None and
            selected[i] is not None
        ):
            key = (i, previous_index, current_index)

            if key in transition_details:
                transition_roads[i] = transition_details[key][1]

    return selected, transition_roads, dp[-1][last_index]


def save_results(samples, selected, transition_roads, total_cost):
    results = []
    matched_errors = []

    for i, (point, candidate) in enumerate(
        zip(samples, selected)
    ):
        if candidate is None:
            results.append({
                "sample": i,
                "matched": False,
                "position": point,
                "projected": None,
                "error_xy": None,
                "road_distance_from_previous": transition_roads[i]
            })
            continue

        segment = candidate["segment"]
        matched_errors.append(candidate["error_xy"])

        results.append({
            "sample": i,
            "matched": True,
            "position": point,
            "segment_a": list(segment["a_id"]),
            "segment_b": list(segment["b_id"]),
            "segment_t": candidate["t"],
            "projected": candidate["projected"],
            "error_xy": candidate["error_xy"],
            "error_3d": candidate["error_3d"],
            "candidate_count": candidate["candidate_count_raw"],
            "candidate_count_retained": candidate["candidate_count_retained"],
            "candidate_rank": candidate["candidate_rank"],
            "road_distance_from_previous": transition_roads[i]
        })

    matched = len(matched_errors)

    output = {
        "version": 5,
        "algorithm": "sequence_graph_constrained_diagnostic",
        "samples": len(samples),
        "matched": matched,
        "unmatched": len(samples) - matched,
        "average_error_xy": (
            sum(matched_errors) / matched
            if matched else None
        ),
        "maximum_error_xy": (
            max(matched_errors)
            if matched else None
        ),
        "sequence_cost": total_cost,
        "results": results
    }

    JSON_OUT.write_text(
        json.dumps(output, ensure_ascii=False, indent=2),
        encoding="utf-8"
    )

    with CSV_OUT.open(
        "w", newline="", encoding="utf-8-sig"
    ) as f:
        writer = csv.writer(f)

        writer.writerow([
            "sample", "matched",
            "x", "y", "z", "heading",
            "segment_a", "segment_b", "segment_t",
            "projected_x", "projected_y", "projected_z",
            "error_xy", "error_3d",
            "road_distance_from_previous"
        ])

        for r in results:
            p = r["position"]
            q = r.get("projected") or {}

            writer.writerow([
                r["sample"],
                r["matched"],
                p["x"], p["y"], p["z"],
                p["heading"],
                r.get("segment_a"),
                r.get("segment_b"),
                r.get("segment_t"),
                q.get("x"),
                q.get("y"),
                q.get("z"),
                r.get("error_xy"),
                r.get("error_3d"),
                r.get("road_distance_from_previous")
            ])

    print("\n=== V5 RESULTS ===")
    print(f"Matched: {matched} / {len(samples)}")
    print(f"Unmatched: {len(samples) - matched}")

    if matched:
        print(
            "Average XY error: "
            f"{sum(matched_errors) / matched:.2f} m"
        )
        print(
            f"Maximum XY error: {max(matched_errors):.2f} m"
        )

    print(f"Sequence cost: {total_cost:.2f}")
    print(f"JSON: {JSON_OUT}")
    print(f"CSV: {CSV_OUT}")


def main():
    print("=== ARIZONA AI TAXI: MAP MATCHING V5 ===")

    nodes = load_graph()

    segments, graph = build_segments(nodes)

    print(f"Road segments: {len(segments):,}")

    samples = load_telemetry()

    print(f"Telemetry samples: {len(samples)}")

    if not samples:
        raise RuntimeError("No telemetry samples found.")

    candidates = generate_candidates(
        samples,
        segments
    )

    selected, transition_roads, total_cost = match_sequence(
        samples,
        candidates,
        graph
    )

    save_results(
        samples,
        selected,
        transition_roads,
        total_cost
    )

    print("\nV5 analysis complete.")
    print("This version does not control the vehicle.")


if __name__ == "__main__":
    main()
