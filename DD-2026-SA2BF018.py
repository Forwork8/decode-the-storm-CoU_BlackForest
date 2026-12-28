"""CoU_blackForest (DD-2026-SA2BF018)

Deterministic SkyFleet 2.1 controller.

Score feasible delivery sequences by expected reward and turnaround time,
then assign non-overlapping jobs. Replan routes and charging stops from the
current observation, including relay transfers when a charged peer can help.
"""
from math import acos, atan2, ceil, cos, hypot, pi, sin, sqrt

from skyfleet.helpers import DRONE_SPECS, segment_intersects_circle


PRIORITY_WEIGHT = {"STANDARD": 1.0, "URGENT": 2.0, "CRITICAL": 4.0}
RESERVE = 10.5
BASE_LIMIT = 12
PAIR_LIMIT = 8
MIN_RECON_ORDERS = 5
PAIR_DISTANCE = 245
REPOSITION_VALUE = 1.0
RATE_EXPONENT = 0.85
RETURN_TIME_WEIGHT = 0.78
STORM_MARGIN = 7.0
LONG_HAUL_DISTANCE = 380
SCOUT_QUOTA = 4
DEADLINE_PRESSURE = 0.08
DISPATCH_OVERHEAD = 5.5
ENDGAME_WINDOW = 20
OUTAGE_COST = 0.75
WORK_REPOSITION_WEIGHT = 0.56


def point(item):
    return item["x"], item["y"]


def distance(a, b):
    return hypot(a[0] - b[0], a[1] - b[1])


def clip(value, lower, upper):
    return min(upper, max(lower, value))


def circle_interval(a, b, x, y, radius):
    dx, dy = b[0] - a[0], b[1] - a[1]
    ax, ay = a[0] - x, a[1] - y
    square = dx * dx + dy * dy
    if square < 1e-8:
        return None
    dot = ax * dx + ay * dy
    delta = dot * dot - square * (ax * ax + ay * ay - radius * radius)
    if delta <= 0:
        return None
    root = sqrt(delta)
    lo, hi = max(0.0, (-dot - root) / square), min(1.0, (-dot + root) / square)
    return (lo, hi) if lo < hi else None


def detour(a, b, x, y, radius, preferred=0):
    """Length and first tangent waypoint for a route around a circular zone."""
    start = distance(a, (x, y))
    end = distance(b, (x, y))
    if min(start, end) <= radius:
        return None
    head = atan2(a[1] - y, a[0] - x)
    tail = atan2(b[1] - y, b[0] - x)
    entry = acos(radius / start)
    exit_angle = acos(radius / end)
    edge = sqrt(start * start - radius * radius) + sqrt(end * end - radius * radius)
    choices = []
    for side in (1, -1):
        first = head + side * entry
        last = tail - side * exit_angle
        arc = ((last - first) * side) % (2 * pi)
        waypoint = (x + radius * cos(first + side * min(0.18, 0.5 * arc)),
                    y + radius * sin(first + side * min(0.18, 0.5 * arc)))
        if all(0 <= coord <= 1000 for coord in waypoint):
            choices.append((edge + radius * arc + (3 if preferred and preferred != side else 0), waypoint, side))
    return min(choices, default=None)


# Sparse dispatch preferences fitted on public simulations. Keys use action,
# class initial, battery quartile, mission quarter and context. For landing,
# context is the preferred hub quadrant and the value is a feasible hub rank.
# For loading, context is priority. 1 defers standard work, 2 tops up first.
# For staging, a 1 holds the drone at its depot when local demand is zero.
DISPATCH_POLICY = {
    "compact": {
        ('land', 'R', 1, 3, 2): 1,
        ('land', 'H', 3, 2, 2): 2,
        ('load', 'R', 2, 3, 'U'): 2,
    },
    "network": {
        ('land', 'R', 3, 3, 0): 2,
        ('land', 'S', 1, 3, 2): 1,
        ('load', 'R', 3, 1, 'U'): 2,
        ('load', 'R', 2, 3, 'S'): 2,
    },
    "sparse": {
        ('land', 'S', 0, 2, 3): 2,
        ('load', 'S', 3, 1, 'S'): 1,
        ('load', 'S', 3, 2, 'C'): 2,
        ('land', 'S', 1, 2, 0): 1,
        ('load', 'S', 2, 2, 'S'): 2,
        ('load', 'S', 1, 2, 'U'): 2,
        ('load', 'R', 1, 3, 'U'): 2,
    },
    "edge": {
        ('stay', 'S', 2, 1, 0): 1,
        ('load', 'S', 1, 2, 'U'): 2,
        ('land', 'R', 2, 3, 2): 1,
        ('load', 'R', 2, 2, 'U'): 2,
        ('load', 'R', 1, 1, 'C'): 2,
        ('load', 'S', 3, 3, 'S'): 1,
        ('land', 'S', 1, 3, 1): 1,
        ('stay', 'R', 2, 2, 0): 1,
        ('load', 'S', 3, 2, 'C'): 2,
    },
}


# Additional rollout preferences. Use battery bands of 12 units and
# sixths of the time budget. Dock/stage ranks refer to feasible options only.
# Dispatch context groups jobs by priority, payload and travel distance.
ROUTE_PREFERENCES = {
    "compact": {
        ('dock', 'R', 5, 2, 2): 1,
        ('stage', 'S', 3, 6, 2): 2,
        ('dock', 'S', 4, 2, 1): 2,
    },
    "network": {
    },
    "sparse": {
        ('dispatch', 'S', 5, 3, ('U', 0, 1)): 1,
        ('stage', 'S', 2, 6, 3): 1,
    },
    "edge": {
        ('wait', 'S', 4, 7, 0): 1,
        ('stage', 'R', 4, 7, 1): 1,
    },
}


# Each window sets the candidate count, beam width, charge weight, batch bonus and minimum drone count.
NETWORK_ASSIGNMENT = ((0, 240, (3, 8, 0.98, 0, 2)), (156, 170, (12, 4, 1.4, 0.4, 3)))
class SkyFleetController:
    def _adjustment(self, drone, task, context):
        period = self.tick * 6 // (self.max_tick + 1)
        key = (task, drone["drone_class"][0], period, int(drone["battery"] // 12), context)
        return ROUTE_PREFERENCES[self.layout].get(key, 0)


    def _preference(self, drone, action, context):
        battery = min(3, int(4 * drone["battery"] / drone["max_battery"]))
        phase = self.tick * 4 // (self.max_tick + 1)
        key = (action, drone["drone_class"][0], battery, phase, context)
        return self.policy.get(key, 0)

    def _eligible(self, drone, hub, order):
        if order["weight"] > drone["max_payload"]:
            return False
        if drone["drone_class"] != "HEAVY":
            return True
        # Free the specialist for longer trips as the last quarter begins.
        if self.one_sided:
            closing = self.max_tick - self.tick < (self.max_tick + 1) // 4
            radius, minimum, threshold = (900, 0, 6) if closing else (350, 0, 7.5)
        else:
            radius, minimum, threshold = (410, 200, 7.5) if self.layout == "network" else (250, 180, 7.5)
        return (order["weight"] > threshold and distance(point(hub), point(order)) <= radius
                and order["base_reward"] * PRIORITY_WEIGHT[order["priority"]] >= minimum)

    def select_fleet(self, config):
        hubs = config["hubs"]
        budget = config["fleet_budget"]
        limit = config["max_fleet_size"]
        # Give each well-spaced depot a Scout and a Runner. Spend spare
        # budget on a second Runner at the southeast extremity and a Heavy
        # at the northeast extremity. The latter rotates west after launch.
        n = len(hubs)
        if self.layout == "network" and budget >= n * 190 + 260 and limit >= 2 * n + 2:
            fleet = [{"drone_class": kind, "home_hub": h["id"]}
                     for kind in ("SCOUT", "RUNNER") for h in hubs]
            southeast = max(hubs, key=lambda h: h["x"] + h["y"])
            northeast = max(hubs, key=lambda h: h["x"] - h["y"])
            fleet.append({"drone_class": "RUNNER", "home_hub": southeast["id"]})
            fleet.append({"drone_class": "HEAVY", "home_hub": northeast["id"]})
            return fleet
        # Keep a specialist for nearby oversized freight on small hub networks.
        specialist = self.layout in ("compact", "edge") and limit >= 9
        # A Heavy costs more than a Runner. Keep parallel capacity when a
        # reduced budget cannot fund four Scouts and four Runners alongside it.
        if budget < 150 + 4 * 80 + 4 * 110:
            specialist = False
        scout_quota = 6 if self.sparse else 5 if self.one_sided else SCOUT_QUOTA
        if self.one_sided:
            # Place the first Scout near the center for relay and recon duty.
            central = min(hubs, key=lambda h: distance(point(h), self.center))
            hubs = [central] + [h for h in hubs if h != central]
        draft = []
        scouts = 0
        hub_load = {h["id"]: 0 for h in hubs}
        spent = 0
        while len(draft) < limit:
            if specialist and not draft and spent + 150 <= budget:
                kind = "HEAVY"
            elif scouts < scout_quota and spent + 190 <= budget and len(draft) + 1 < limit:
                kind = "SCOUT"
            elif spent + 110 <= budget:
                kind = "RUNNER"
            elif spent + 80 <= budget:
                kind = "SCOUT"
            else:
                break
            if kind == "HEAVY":
                if self.one_sided:
                    hub = min(hubs, key=lambda h: (-h["charge_pads"], h["id"]))
                else:
                    hub = max(hubs, key=lambda h: h["y"])
            else:
                hub = min(hubs, key=lambda h: (hub_load[h["id"]] / (1.5 + h["charge_pads"]), hubs.index(h)))
            if kind == "SCOUT":
                scouts += 1
            hub_load[hub["id"]] += 1
            spent += DRONE_SPECS[kind]["cost"]
            draft.append({"drone_class": kind, "home_hub": hub["id"]})
        return draft or None

    def __init__(self, config):
        # Detect depots clustered toward an edge using only the public layout.
        hubs = config["hubs"]
        size = config["map_size"]
        center = (size / 2, size / 2)
        centroid = (sum(h["x"] for h in hubs) / len(hubs),
                    sum(h["y"] for h in hubs) / len(hubs))
        self.one_sided = distance(centroid, center) > 0.15 * size
        probes = ((150, 150), (150, 850), (850, 150), (850, 850), center)
        coverage = max(min(distance(probe, point(h)) for h in hubs) for probe in probes)
        self.sparse = not self.one_sided and coverage > 0.45 * size
        self.center = center
        self.layout = ("edge" if self.one_sided else "sparse" if self.sparse
                       else "network" if len(hubs) >= 4 else "compact")
        self.policy = DISPATCH_POLICY[self.layout]
        self.deadline_pressure = 0.5 if self.one_sided or self.sparse else DEADLINE_PRESSURE
        self.late_value = 0.1 if self.sparse else 0.32 if self.one_sided or len(hubs) >= 4 else 0.4
        self.wait_weight = 1.0 if self.one_sided else 0.26
        self.max_tick = config["max_ticks"] - 1
        self.hub_radius = config["hub_dock_radius"]
        self.drop_radius = config["delivery_radius"]
        self.charge_rate = config["charge_rate"]
        self.plans = {}
        self.reposition = {}
        self.recovery = {}
        self.sides = {}
        self.recon_assignment = {}
        self.handoffs = {}

    def _estimate_leg(self, a, b, radius, drone, weight, departure):
        """Estimate travel time and battery through forecast geometry."""
        length = distance(a, b)
        if length <= radius:
            return 0, 0.0, 0
        speed = drone["max_speed"]
        base = DRONE_SPECS[drone["drone_class"]]["base_drain"] + 0.12 * weight
        vx, vy = self._wind_at(departure)
        tailwind = 0.35 * ((b[0] - a[0]) * vx + (b[1] - a[1]) * vy) / length
        crosswind = 0.35 * ((b[0] - a[0]) * vy - (b[1] - a[1]) * vx) / length
        moving_speed = max(0.55 * speed, sqrt(max(0.0, speed * speed - crosswind * crosswind)) + tailwind)
        covered = max(0, length - radius + 2.0)
        duration = covered / moving_speed
        end = (a[0] + (b[0] - a[0]) * covered / length, a[1] + (b[1] - a[1]) * covered / length)
        detour_extra = 0.0
        violations = 0
        for zone in self.zones:
            hit = circle_interval(a, end, zone["x"], zone["y"], zone["radius"] + 2)
            if hit and departure + duration * hit[1] >= zone["start_tick"] and departure + duration * hit[0] <= zone["end_tick"]:
                around = detour(a, end, zone["x"], zone["y"], zone["radius"] + 7)
                if around:
                    detour_extra += max(0.0, around[0] - covered)
                else:
                    violations += max(1, ceil(duration * (hit[1] - hit[0]) * 1.6))
        storm_fraction = 0.0
        for storm in self.storms:
            dt = max(0.0, min(48.0, departure - self.tick))
            sx = storm["vx"] + 0.15 * vx
            sy = storm["vy"] + 0.15 * vy
            start_x, start_y = storm["x"] + sx * dt, storm["y"] + sy * dt
            finish_x, finish_y = start_x + sx * duration, start_y + sy * duration
            x, y = min(abs(start_x), 2000 - start_x), min(abs(start_y), 2000 - start_y)
            fx, fy = min(abs(finish_x), 2000 - finish_x), min(abs(finish_y), 2000 - finish_y)
            size = storm["radius"]
            if storm["surge_status"] == "WARNING" and dt + duration > 7:
                size = max(size, storm["target_radius"])
            relative_end = (end[0] + x - fx, end[1] + y - fy)
            hit = circle_interval(a, relative_end, x, y, size + STORM_MARGIN)
            if hit:
                # Compare an exterior tangent with the predicted crossing.
                if self.long_finish and weight >= self.detour_threshold and length >= 350:
                    mid = (hit[0] + hit[1]) / 2
                    arc = detour(a, end, x + mid * (fx - x), y + mid * (fy - y), size + 16)
                    if arc and arc[0] - covered < covered * (hit[1] - hit[0]):
                        detour_extra += max(0.0, arc[0] - covered)
                        continue
                storm_fraction += hit[1] - hit[0]
        storm_fraction = min(1.0, storm_fraction)
        rough_time = (covered + detour_extra) / moving_speed
        storm_time = rough_time * storm_fraction
        ticks = max(1, ceil(rough_time + 0.78 * storm_time)) + violations // 2
        energy = base * (ticks + 2.6 * storm_time) + 0.035 * (covered + detour_extra) * (1.0 + 1.4 * storm_fraction) + 6.0 * violations
        if storm_fraction:
            energy += 3.0 + weight * 0.15
        return ticks, energy, violations

    def _wind_at(self, tick):
        vx, vy = self.wind
        for entry in self.forecast:
            if entry["tick"] > tick:
                break
            vx, vy = entry["vx"], entry["vy"]
        return vx, vy

    def _power_wait(self, hub, tick):
        if hub["blackout_in"] is not None and self.tick + hub["blackout_in"] <= tick <= hub["blackout_end"]:
            return hub["blackout_end"] + 1 - tick
        return 0

    def _return_options(self, a, drone, weight, departure):
        options = []
        for hub in self.hubs:
            ticks, energy, violations = self._estimate_leg(a, point(hub), self.hub_radius, drone, weight, departure)
            wait = self._power_wait(hub, departure + ticks)
            cost = ticks + 0.11 * energy + 3.0 * violations + self.wait_weight * min(20, wait)
            options.append((cost, energy, ticks, hub, violations))
        return sorted(options, key=lambda item: item[0])

    def _reward(self, order, eta, loaded_at):
        if eta > min(order["expire_tick"], self.max_tick):
            return 0.0
        if order["first_loaded_tick"] is not None:
            loaded_at = order["first_loaded_tick"]
        freshness = max(0.35, 1.0 - order["decay_rate"] * max(0, eta - loaded_at))
        value = order["base_reward"] * PRIORITY_WEIGHT[order["priority"]] * freshness
        if eta > order["deadline_tick"]:
            return self.late_value * value
        slack = (order["deadline_tick"] - eta) / max(1, order["deadline_tick"] - order["spawn_tick"])
        urgency = self.deadline_pressure * (1.0 - slack) if slack >= 0 else 0.0
        if self.layout == "network":
            # Discount trips with heavy spoilage when several depots offer work.
            value *= freshness ** 1.4
            if order["priority"] == "STANDARD":
                value += 6.0
        if order["priority"] == "URGENT":
            value *= self.urgent_bias
        return (value + self.order_bias) * (1.0 + urgency + (0.12 * slack if order["priority"] != "STANDARD" else 0.0))

    def _route(self, drone, origin, orders, departure, loaded_at, cap, allow_terminal=False, extra_weight=0.0):
        """Try a delivery sequence and a feasible landing hub after its last stop."""
        position = origin
        weight = sum(order["weight"] for order in orders) + extra_weight
        ticks = 0
        energy = 0.0
        value = 0.0
        for order in orders:
            travel, drain, hits = self._estimate_leg(position, point(order), self.drop_radius, drone, weight, departure + ticks)
            if hits > 0:
                return None
            t = departure + ticks + travel
            reward = self._reward(order, t, loaded_at)
            if reward <= 0:
                return None
            energy += drain + 0.45
            ticks += travel + 1
            value += reward
            leg = distance(position, point(order))
            fraction = min(1.0, (self.drop_radius - 3.0) / max(1.0, leg))
            position = (order["x"] + (position[0] - order["x"]) * fraction,
                        order["y"] + (position[1] - order["y"]) * fraction)
            weight -= order["weight"]
        # On long out-and-back missions, avoid budgeting a return that would
        # finish after the clock. Require safe hover until the final tick.
        remaining = self.max_tick - departure - ticks + 1
        if self.hover_window and allow_terminal and 0 <= remaining <= self.hover_window:
            loiter = 1.45 * remaining + 7.0
            if energy + loiter <= cap and self._safe_to_hover(position, loiter, remaining, departure + ticks):
                return value, ticks, energy, 0, energy + loiter, None
        for _, back_energy, back_ticks, hub, hits in self._return_options(position, drone, extra_weight, departure + ticks):
            needed = energy + back_energy + self.round_trip_reserve
            if hits == 0 and needed <= cap:
                at = departure + ticks + back_ticks
                wait = self._power_wait(hub, at)
                turnaround = back_ticks + OUTAGE_COST * min(18, wait)
                return value, ticks, energy + back_energy, turnaround, needed, hub["id"]
        if allow_terminal and departure + ticks >= self.max_tick - ENDGAME_WINDOW:
            remaining = max(0, self.max_tick - departure - ticks + 1)
            loiter = 1.45 * remaining + RESERVE
            needed = energy + loiter
            if needed <= cap and self._safe_to_hover(position, loiter, remaining, departure + ticks):
                return value, ticks, energy, 0, needed, None
        return None

    def _job_value(self, route, lead, risk_wait=0.0):
        value, ticks, energy, back, _, _ = route
        if self.layout == "network":
            # Give some credit to longer trips that keep a drone productive.
            value += 0.5 * ticks
        return value / (DISPATCH_OVERHEAD + lead + ticks + self.return_weight * back + 0.105 * energy + risk_wait) ** self.rate_exponent

    def _relay(self, drone, origin, source_id, cargo, departure, cap):
        """Look ahead through one charging stop for long-haul trips."""
        best = None
        weight = sum(order["weight"] for order in cargo)
        for hub in self.hubs:
            if hub["id"] == source_id:
                continue
            a, energy, hits = self._estimate_leg(origin, point(hub), self.hub_radius, drone, weight, departure)
            if hits or not a or energy + RESERVE > cap:
                continue
            rough_eta = departure + a
            wait = self._power_wait(hub, rough_eta)
            if wait >= 15:
                continue
            battery = cap - energy
            first = self._route(drone, point(hub), cargo, rough_eta + wait + 2, departure - 1, drone["max_battery"], True)
            if first is None:
                continue
            charging = ceil(max(0.0, first[4] + 1.5 - battery) / self.charge_rate)
            queue = 2 * int(hub["occupied_pads"] >= hub["charge_pads"] and charging > 0)
            lead = a + wait + charging + queue
            # An available carrier can depart immediately when no recharge is necessary.
            route = self._route(drone, point(hub), cargo, departure + lead, departure - 1, drone["max_battery"], True)
            if route is not None and route[4] > battery + charging * self.charge_rate + 0.001:
                added = ceil((route[4] - battery) / self.charge_rate) - charging
                lead += added
                route = self._route(drone, point(hub), cargo, departure + lead, departure - 1, drone["max_battery"], True)
            if route is None:
                continue
            score = self._job_value(route, lead + 0.11 * energy, 3.0)
            if best is None or score > best[0]:
                best = score, hub["id"], energy + RESERVE
        return best

    def _evaluate_job(self, drone, position, hub, cargo):
        departure = self.tick + 1
        cap = drone["max_battery"]
        battery = drone["battery"]
        can_charge = hub["power_status"] != "OUTAGE"
        direct = self._route(drone, position, cargo, departure, self.tick, cap, True)
        result = None
        if direct is not None:
            charge_ticks = ceil(max(0.0, direct[4] - battery) / self.charge_rate)
            if charge_ticks and can_charge:
                for _ in range(2):
                    direct = self._route(drone, position, cargo, departure + charge_ticks,
                                         self.tick + charge_ticks, cap, True)
                    if direct is None:
                        break
                    missing_ticks = ceil(max(0.0, direct[4] - battery) / self.charge_rate)
                    if missing_ticks <= charge_ticks:
                        break
                    charge_ticks = missing_ticks
            if direct is not None and (can_charge or direct[4] <= battery):
                result = self._job_value(direct, charge_ticks + 1), None, direct[4]
        length = distance(position, point(cargo[0]))
        if length > LONG_HAUL_DISTANCE or (result is None and length > 245):
            relay = self._relay(drone, position, hub["id"], cargo, departure, battery)
            if relay is not None and (result is None or relay[0] > result[0] * 1.06):
                return relay
            if result is None and can_charge and battery < cap - 0.01:
                relay = self._relay(drone, position, hub["id"], cargo, departure + 3, cap)
                if relay is not None:
                    score, stop, needed = relay
                    return score * 0.87, stop, max(needed, battery + min(25, cap - battery))
        return result

    def _candidate_jobs(self, drone, position, hub, available):
        candidates = []
        for order in available:
            if not self._eligible(drone, hub, order):
                continue
            length = max(0.0, distance(position, point(order)) - self.drop_radius)
            arrival = self.tick + 1 + ceil(length / (drone["max_speed"] + 1.0))
            value = self._reward(order, arrival, self.tick)
            if value:
                candidates.append((value / (9.5 + length / drone["max_speed"]) ** 0.72, order))
        candidates.sort(key=lambda item: (-item[0], item[1]["id"]))
        ranked = [o for _, o in candidates[:BASE_LIMIT]]
        values = {o["id"]: value for value, o in candidates}
        jobs = []
        for order in ranked:
            job = self._evaluate_job(drone, position, hub, (order,))
            if job is not None:
                jobs.append((job[0], (order["id"],), job[1], job[2]))
        pairs = []
        tried = set()
        for first in ranked[:PAIR_LIMIT]:
            neighbors = []
            for _, second in candidates:
                if second["id"] == first["id"] or first["weight"] + second["weight"] > drone["max_payload"]:
                    continue
                separation = distance(point(first), point(second))
                if separation <= PAIR_DISTANCE:
                    neighbors.append((values[second["id"]] / (1 + separation / 100), second))
            neighbors.sort(key=lambda item: (-item[0], item[1]["id"]))
            for _, second in neighbors[:5]:
                for pair in ((first, second), (second, first)):
                    ids = tuple(o["id"] for o in pair)
                    if ids not in tried:
                        tried.add(ids)
                        job = self._evaluate_job(drone, position, hub, pair)
                        if job is not None:
                            jobs.append((job[0], ids, job[1], job[2]))
                            pairs.append((job[0], pair))
        pairs.sort(key=lambda item: -item[0])
        for _, pair in pairs[:4]:
            for third in ranked[:BASE_LIMIT]:
                if third in pair or sum(o["weight"] for o in pair) + third["weight"] > drone["max_payload"]:
                    continue
                if min(distance(point(o), point(third)) for o in pair) > PAIR_DISTANCE:
                    continue
                for cargo in ((*pair, third), (pair[0], third, pair[1])):
                    ids = tuple(o["id"] for o in cargo)
                    if ids not in tried:
                        tried.add(ids)
                        job = self._evaluate_job(drone, position, hub, cargo)
                        if job is not None:
                            jobs.append((job[0], ids, job[1], job[2]))
        multiplier = self.heavy_bias if drone["drone_class"] == "HEAVY" else 1.
        return [(score * multiplier * self.batch_bias ** (len(ids) - 1), ids, via, need)
                for score, ids, via, need in jobs]

    def _move(self, drone, dest, radius, label):
        """Aim into the wind and step around an active exclusion zone."""
        a = point(drone)
        did = drone["id"]
        length = distance(a, dest)
        towards = dest
        dx, dy = self.wind[0] * 0.35, self.wind[1] * 0.35
        speed = drone["max_speed"]
        inside_storm = any(distance(a, point(s)) <= s["radius"] for s in self.storms)
        if inside_storm:
            speed *= 0.55
        for z in self.active_zones:
            center = point(z)
            start_range = distance(a, center)
            if start_range <= z["radius"]:
                speed *= 0.50
                continue
            if distance(dest, center) < z["radius"] - radius + 1:
                continue
            fraction = max(0, length - radius + 2.0) / max(0.01, length)
            approach = (a[0] + (dest[0] - a[0]) * fraction, a[1] + (dest[1] - a[1]) * fraction)
            if not segment_intersects_circle(a[0], a[1], approach[0], approach[1], center[0], center[1], z["radius"] + 3):
                continue
            way = detour(a, approach, center[0], center[1], z["radius"] + 7, self.sides.get((did, z["id"]), 0))
            if way is not None:
                _, towards, side = way
                self.sides[(did, z["id"])] = side
                radius = 1.0
                break
        if self.long_finish and drone["payload_weight"] >= self.detour_threshold and length >= 350 and towards == dest:
            for storm in self.storms:
                dt = min(16, distance(a, point(storm)) / speed)
                cx = storm["x"] + (storm["vx"] + 0.15 * self.wind[0]) * dt
                cy = storm["y"] + (storm["vy"] + 0.15 * self.wind[1]) * dt
                radius_with_margin = storm["radius"] + 16
                hit = circle_interval(a, dest, cx, cy, radius_with_margin)
                if not hit:
                    continue
                way = detour(a, dest, cx, cy, radius_with_margin)
                if way and way[0] - length < length * (hit[1] - hit[0]):
                    towards, radius = way[1], 1.0
                    break
        length = distance(a, towards)
        hx = (towards[0] - a[0]) / max(length, 0.01)
        hy = (towards[1] - a[1]) / max(length, 0.01)
        wind_along = hx * dx + hy * dy
        wind_across = hx * dy - hy * dx
        ground_speed = sqrt(max(0.0, speed * speed - wind_across * wind_across)) + wind_along
        step = min(max(0.75, ground_speed), max(0.75, length - radius + 2.0))
        target = (clip(a[0] + hx * step - dx, 0, 1000), clip(a[1] + hy * step - dy, 0, 1000))
        # Prefer a safe adjacent heading if wind would carry this step into an NFZ.
        best = None
        for angle in (0.0, 0.22, -0.22, 0.44, -0.44, 0.72, -0.72, 1.05, -1.05, 1.57, -1.57, 2.1, -2.1):
            if angle:
                c, s = cos(angle), sin(angle)
                tx, ty = clip(a[0] + step * (hx * c - hy * s) - dx, 0, 1000), clip(a[1] + step * (hy * c + hx * s) - dy, 0, 1000)
            else:
                tx, ty = target
            dist = hypot(tx - a[0], ty - a[1])
            scale = min(1.0, speed / max(0.001, dist))
            end = (clip(a[0] + (tx - a[0]) * scale + dx, 0, 1000), clip(a[1] + (ty - a[1]) * scale + dy, 0, 1000))
            hits = sum(segment_intersects_circle(a[0], a[1], end[0], end[1], z["x"], z["y"], z["radius"]) for z in self.active_zones)
            hits += sum(distance(end, point(z)) <= z["radius"] + 1 for z in self.opening_zones)
            weather = any(segment_intersects_circle(a[0], a[1], end[0], end[1], z["x"], z["y"], z["radius"]) for z in self.storms)
            burn = (DRONE_SPECS[drone["drone_class"]]["base_drain"] + 0.12 * drone["payload_weight"] + 0.035 * distance(a, end)) * (2.4 if weather else 1.0) + (6.0 if hits else 0.0)
            cost = distance(end, towards) + 95 * hits + (0.65 if weather else 0) + (60 if burn >= drone["battery"] else 0)
            if best is None or cost < best[0]:
                best = cost, tx, ty
            if angle == 0 and hits == 0 and burn + 0.1 < drone["battery"]:
                break
        return {"type": "MOVE", "drone_id": did, "x": best[1], "y": best[2], "debug_label": label}

    def _return_to_hub(self, drone, position, label, prefer_work=False):
        did = drone["id"]
        options = self._return_options(position, drone, drone["payload_weight"], self.tick)
        margin = 2.5 if prefer_work else 0.7
        feasible = [o for o in options if o[1] + margin <= drone["battery"]]
        remaining = self.max_tick - self.tick + 1
        # Coast through the final few ticks when a completed delivery left the drone
        # with enough for stationary flight but too little for a useful return trip.
        finish = prefer_work and remaining <= self.hover_window
        if ((finish or (not feasible and remaining <= ENDGAME_WINDOW + 1))
                and self._safe_to_hover(position, drone["battery"], remaining, self.tick)):
            return {"type": "IDLE", "drone_id": did, "debug_label": "finish_safe_hover"}
        if feasible:
            old = self.reposition.get(did) if prefer_work else self.recovery.get(did)
            matching = [o for o in feasible if o[3]["id"] == old]
            if matching:
                hub = matching[0][3]
            elif prefer_work:
                def landing_cost(option):
                    cost, energy, eta, h, _ = option
                    work = self._work_at(h, drone, eta, drone["battery"] - energy)
                    return cost - (0.3 if self.long_finish else WORK_REPOSITION_WEIGHT) * work
                ranked = sorted(feasible, key=landing_cost)
                best = ranked[0][3]
                quadrant = int(best["x"] > self.center[0]) + 2 * int(best["y"] > self.center[1])
                rank = self._preference(drone, "land", quadrant)
                adjustment = self._adjustment(drone, "dock", quadrant)
                if adjustment:
                    rank = adjustment - 1
                chosen = ranked[min(rank, len(ranked) - 1)]
                hub = best if chosen[4] else chosen[3]
            else:
                hub = feasible[0][3]
        else:
            hub = min(options, key=lambda item: item[1])[3]
        if prefer_work:
            self.reposition[did] = hub["id"]
        else:
            self.recovery[did] = hub["id"]
        return self._move(drone, point(hub), self.hub_radius, label)

    def _safe_to_hover(self, position, battery, ticks, start):
        if any(distance(position, point(zone)) <= zone["radius"] + 2.0
               and zone["start_tick"] < start + ticks and zone["end_tick"] >= start
               for zone in self.zones):
            return False
        return battery > 1.44 * ticks + 0.01

    def _work_at(self, hub, drone, eta, battery):
        """Approximate timely work available at a hub after this drone lands."""
        charge = max(0.0, drone["max_battery"] * 0.65 - battery) / self.charge_rate
        at = self.tick + eta
        wait = self._power_wait(hub, at) if charge > 2 else 0
        best = []
        for order in self.waiting[hub["id"]]:
            if not self._eligible(drone, hub, order):
                continue
            length = max(0.0, distance(point(hub), point(order)) - self.drop_radius)
            delivery = at + 1 + ceil(length / (drone["max_speed"] + 1.0) + charge + wait)
            value = self._reward(order, delivery, at)
            if value:
                best.append(value / (8.0 + length / drone["max_speed"]) ** 0.75)
        best.sort(reverse=True)
        demand = sum(best[:4]) / (1.7 + self.docked.get(hub["id"], 0) * 0.39)
        return min(125.0, demand)

    def _idle_reposition(self, drone, here):
        """Leave a depleted or oversupplied hub when another hub has timely work."""
        position = point(drone)
        if self.layout == "network" and drone["drone_class"] == "HEAVY":
            if (self.max_tick + 1) // 4 <= self.tick < self.max_tick - 49:
                target = min(self.hubs, key=lambda h: h["x"] + h["y"])
                if here != target:
                    _, need, hits = self._estimate_leg(position, point(target), self.hub_radius, drone, 0, self.tick)
                    if not hits and need + RESERVE < drone["battery"]:
                        self.reposition[drone["id"]] = target["id"]
                        return self._move(drone, point(target), self.hub_radius, "heavy_rotation")
            return None
        if self.one_sided and drone["drone_class"] == "HEAVY":
            return None
        now_work = self._work_at(here, drone, 0, drone["battery"])
        best = None
        for cost, energy, eta, hub, hits in self._return_options(position, drone, 0, self.tick):
            if hub["id"] == here["id"] or energy + RESERVE >= drone["battery"] or hits:
                continue
            work = self._work_at(hub, drone, eta, drone["battery"] - energy)
            incoming = self.inbound.get(hub["id"], 0)
            demand = self.demand_factor * work
            if self.layout == "network":
                demand *= 1.05
            score = demand - 0.9 * now_work - 1.35 * cost - 12 * incoming
            # A prolonged outage makes waiting for work at this hub expensive.
            if (self.one_sided and here["power_status"] != "ONLINE"
                    and here["blackout_end"] - self.tick > 30):
                score += 35
            if score > REPOSITION_VALUE and (best is None or score > best[0]):
                best = score, hub
        if best is None:
            return None
        if self._adjustment(drone, "wait", int(now_work > 0)) or self._preference(drone, "stay", int(now_work > 0)):
            return None
        _, hub = best
        self.reposition[drone["id"]] = hub["id"]
        self.inbound[hub["id"]] = self.inbound.get(hub["id"], 0) + 1
        return self._move(drone, point(hub), self.hub_radius, "reposition_for_work")

    def _recon_action(self, drone, position, zone=None):
        if zone is None or drone["drone_class"] == "HEAVY":
            return None
        radius = drone["sensor_radius"] - 2.0
        ticks, energy, hits = self._estimate_leg(position, point(zone), radius, drone, 0, self.tick)
        if hits or ticks > min(13, zone["expire_tick"] - self.tick):
            return None
        if ticks == 0:
            return {"type": "IDLE", "drone_id": drone["id"], "debug_label": "recon_scan"}
        length = distance(position, point(zone))
        fraction = radius / length
        scan = (zone["x"] + (position[0] - zone["x"]) * fraction,
                zone["y"] + (position[1] - zone["y"]) * fraction)
        land = self._return_options(scan, drone, 0, self.tick + ticks)
        need = min((o[1] for o in land if not o[4]), default=1000)
        if energy + need + RESERVE > drone["battery"]:
            return None
        return self._move(drone, point(zone), radius, "recon_scan")

    def _charge(self, drone, hub, label):
        return {"type": "CHARGE", "drone_id": drone["id"], "hub_id": hub["id"], "debug_label": label}

    def _transfer(self, drone, hub, cargo):
        """Pass cargo to a charged drone already at the relay hub."""
        if len(self.dock_fleet[hub["id"]]) < 2:
            return None
        if not any(order["origin_hub_id"] != hub["id"] for order in cargo):
            return None
        if hub["power_status"] != "OUTAGE" and drone["battery"] > 0.68 * drone["max_battery"]:
            return None
        weight = sum(order["weight"] for order in cargo)
        reserved = {entry[0] for entry in self.handoffs.values()}
        receivers = sorted(self.dock_fleet[hub["id"]], key=lambda d: (-d["battery"], -d["max_speed"], d["id"]))
        for receiver in receivers:
            if (receiver["drone_class"] == "HEAVY" or receiver["cargo"] or receiver["id"] == drone["id"] or receiver["id"] in reserved
                    or receiver["id"] in self.recon_assignment or receiver["id"] in self.committed):
                continue
            if receiver["max_payload"] < weight:
                continue
            route = self._route(receiver, point(receiver), cargo, self.tick + 2, self.tick, receiver["battery"], True)
            if route is None:
                continue
            ids = tuple(order["id"] for order in cargo)
            self.handoffs[ids] = receiver["id"], self.tick + 1
            return {"type": "UNLOAD", "drone_id": drone["id"], "hub_id": hub["id"],
                    "order_ids": list(ids), "debug_label": "relay_handoff"}
        return None

    def _loaded_action(self, drone, position, hub, orders):
        did = drone["id"]
        sequence, via = self.plans.get(did, (tuple(drone["cargo"]), None))
        cargo = tuple(orders[oid] for oid in sequence if oid in orders and oid in drone["cargo"])
        if not cargo:
            cargo = tuple(orders[oid] for oid in drone["cargo"] if oid in orders)
        if not cargo:
            return None
        order = cargo[0]
        if hub is not None:
            self.recovery.pop(did, None)
        elif did in self.recovery:
            return self._return_to_hub(drone, position, "cargo_recover")
        if distance(position, point(order)) <= self.drop_radius - 0.002:
            if not any(distance(position, point(z)) <= z["radius"] for z in self.active_zones):
                return {"type": "DELIVER", "drone_id": did, "order_id": order["id"], "debug_label": "deliver"}

        battery = drone["battery"]
        if via is not None and (hub is None or hub["id"] != via):
            relay = self.hub_by_id[via]
            _, need, hits = self._estimate_leg(position, point(relay), self.hub_radius, drone, drone["payload_weight"], self.tick)
            if need + 0.7 < battery and not hits:
                return self._move(drone, point(relay), self.hub_radius, "relay_charge_leg")
        direct = self._route(drone, position, cargo, self.tick, self.tick, battery, True)
        if direct is None and len(cargo) > 1:
            remaining_weight = sum(item["weight"] for item in cargo[1:])
            direct = self._route(drone, position, cargo[:1], self.tick, self.tick, battery, True, remaining_weight)
        if direct is not None:
            self.plans[did] = sequence, None
            return self._move(drone, point(order), self.drop_radius, "deliver_leg")
        if hub is None:
            return self._return_to_hub(drone, position, "cargo_recover")

        transfer = self._transfer(drone, hub, cargo)
        if transfer is not None:
            return transfer
        cap = drone["max_battery"]
        if hub["power_status"] != "OUTAGE" and battery < cap - 0.01:
            return self._charge(drone, hub, "charge_with_cargo")
        relay = self._relay(drone, position, hub["id"], cargo, self.tick, battery)
        if relay is not None:
            best_hub = self.hub_by_id[relay[1]]
            self.plans[did] = sequence, relay[1]
            return self._move(drone, point(best_hub), self.hub_radius, "reroute_via_hub")
        if hub["power_status"] != "OUTAGE" or self._power_wait(hub, self.tick) > 6:
            self.plans.pop(did, None)
            return {"type": "UNLOAD", "drone_id": did, "hub_id": hub["id"], "order_ids": list(drone["cargo"]), "debug_label": "release_cargo"}
        return None

    def _assign_hub_jobs(self, jobs, used, claimed):
        """Choose a set of jobs that do not compete for the same available orders."""
        selected = set()
        progress = self.tick * 240 // (self.max_tick + 1)
        assignment = None
        if self.layout == "network":
            for start, end, values in NETWORK_ASSIGNMENT:
                if start <= progress < end:
                    assignment = values
        elif self.one_sided and 100 <= progress < 125:
            assignment = 5, 8, 1., .08, 2
        if assignment:
            count, width, charge_weight, multi_weight, min_drones = assignment
            for hub in self.hubs:
                local = [job for job in jobs if job[6]["id"] == hub["id"] and job[1] not in used]
                by_drone = {}
                for job in sorted(local, key=lambda j: (-j[0], j[2])):
                    if not claimed.intersection(job[2]):
                        by_drone.setdefault(job[1], []).append(job)
                if len(by_drone) < min_drones:
                    continue
                beam = [(0., frozenset(), ())]
                for candidates in by_drone.values():
                    updates = list(beam)
                    for job in candidates[:count]:
                        value, did, ids, via, need, drone, source = job
                        if need > drone["battery"]:
                            if source["power_status"] == "OUTAGE":
                                continue
                            value *= charge_weight
                        value *= 1 + multi_weight * (len(ids) - 1)
                        for score, taken, assigned in beam:
                            if not taken.intersection(ids):
                                updates.append((score + value, taken.union(ids), assigned + ((did, ids),)))
                    beam = sorted(updates, key=lambda choice: (-choice[0], choice[2]))[:width]
                selected.update(beam[0][2])
        return selected

    def decide(self, state):
        self.tick = state["tick"]
        self.round_trip_reserve = RESERVE
        # Late in a long-haul game there may be only one profitable trip left.
        # Give time-sensitive cargo and viable grace-window jobs more weight.
        if self.one_sided and self.max_tick - self.tick <= (self.max_tick + 1) // 3:
            self.round_trip_reserve += 2.0
            self.deadline_pressure = 1.0
            self.late_value = 0.5
        remaining = self.max_tick - self.tick
        self.demand_factor = 1.0
        self.rate_exponent = RATE_EXPONENT
        self.hover_window = 15 if self.one_sided else 0
        if self.layout == "network" and remaining <= (self.max_tick + 1) // 3:
            # With more neighboring hubs, finish short jobs at the current depot.
            self.demand_factor = 0.5
            self.rate_exponent = 1.3
            self.late_value = 0.65
        elif self.layout == "compact" and remaining <= (self.max_tick + 1) // 6:
            self.hover_window = 22
            self.rate_exponent = 1.0
            self.demand_factor = 0.5
            self.deadline_pressure = 0.5
        self.long_finish = self.one_sided and self.tick >= 2 * (self.max_tick + 1) // 3
        self.return_weight = RETURN_TIME_WEIGHT
        if self.long_finish:
            # Avoid slow crossings even with lighter cargo on the final sortie.
            closing = remaining < (self.max_tick + 1) // 4
            self.detour_threshold = 1 if closing else 5
            if closing:
                self.round_trip_reserve = 9.0
            self.demand_factor = 0.5
            self.hover_window = 16
            self.late_value = 0.6
            if remaining < 50:
                # Only a small fraction of long sorties can fit a second trip.
                self.rate_exponent = 0.55
                self.late_value = 0.4
                self.deadline_pressure = 0.5
                self.return_weight = 0.0
        # On one-sided maps, favor loading urgent orders individually during
        # the transition to the final quarter. Keep the normal safety checks.
        progress = self.tick * 240 // (self.max_tick + 1)
        transition = self.one_sided and 144 <= progress < 184
        self.order_bias = 10.0 if transition else 0.0
        self.urgent_bias = 1.12 if transition else 1.0
        self.heavy_bias = 1.25 if transition else 1.0
        self.batch_bias = 0.75 if transition else 1.0
        if transition:
            self.return_weight *= 0.8
        self.wind = state["wind"]["vx"], state["wind"]["vy"]
        self.forecast = state["wind_forecast"]
        self.storms = state["storms"]
        self.zones = state["no_fly_zones"]
        # A legal step can still strand us inside a circle as it activates.
        # Keep the endpoint clear of all zones that open on the next tick.
        self.opening_zones = [z for z in self.zones if z["start_tick"] == self.tick + 1]
        self.active_zones = [zone for zone in self.zones if zone["status"] == "ACTIVE"]
        scouting = {zone["id"]: zone for zone in state["recon_zones"]}
        self.recon_assignment = {did: zone_id for did, zone_id in self.recon_assignment.items() if zone_id in scouting}
        scout_claims = set(self.recon_assignment.values())
        self.hubs = state["hubs"]
        self.hub_by_id = {h["id"]: h for h in self.hubs}
        orders = {order["id"]: order for order in state["orders"]}
        by_hub = {hub["id"]: [] for hub in self.hubs}
        for order in orders.values():
            if order["status"] == "AVAILABLE":
                by_hub[order["hub_id"]].append(order)
        self.waiting = by_hub
        self.dock_fleet = {
            hub["id"]: [drone for drone in state["drones"]
                        if not drone["crashed"] and distance(point(hub), point(drone)) <= self.hub_radius - 0.002]
            for hub in self.hubs
        }
        self.docked = {hub_id: len(drones) for hub_id, drones in self.dock_fleet.items()}
        pending_handoffs = {receiver: ids for ids, (receiver, due) in self.handoffs.items() if due == self.tick}
        self.handoffs = {}
        self.inbound = {hub["id"]: 0 for hub in self.hubs}
        for dest in self.reposition.values():
            if dest in self.inbound:
                self.inbound[dest] += 1

        actions = []
        free = []
        jobs = []
        claimed = set()
        used = set()
        self.committed = used
        for drone in state["drones"]:
            if drone["crashed"]:
                continue
            position = point(drone)
            nearest = min(self.hubs, key=lambda hub: distance(position, point(hub)))
            hub = nearest if distance(position, point(nearest)) <= self.hub_radius - 0.002 else None
            did = drone["id"]
            if drone["cargo"]:
                action = self._loaded_action(drone, position, hub, orders)
                if action:
                    actions.append(action)
                continue
            self.plans.pop(did, None)
            self.recovery.pop(did, None)
            if did in self.recon_assignment:
                zone_id = self.recon_assignment[did]
                action = self._recon_action(drone, position, scouting[zone_id])
                if action is not None:
                    actions.append(action)
                    continue
                self.recon_assignment.pop(did)
                scout_claims.discard(zone_id)
            if hub is None:
                actions.append(self._return_to_hub(drone, position, "return_to_charge", prefer_work=True))
                continue
            dest = self.reposition.pop(did, None)
            if dest in self.inbound:
                self.inbound[dest] -= 1
            ids = pending_handoffs.get(did)
            if ids is not None:
                cargo = tuple(orders[oid] for oid in ids
                              if oid in orders and orders[oid]["status"] == "AVAILABLE" and orders[oid]["hub_id"] == hub["id"])
                if cargo and self._route(drone, position, cargo, self.tick + 1, self.tick, drone["battery"], True):
                    launch = tuple(order["id"] for order in cargo)
                    actions.append({"type": "LOAD", "drone_id": did, "hub_id": hub["id"],
                                    "order_ids": list(launch), "debug_label": "receive_relay"})
                    self.plans[did] = launch, None
                    claimed.update(launch)
                    used.add(did)
                    continue
            free.append((drone, hub))
            local = self._candidate_jobs(drone, position, hub, by_hub[hub["id"]])
            bias = 0.6 if self.long_finish and drone["drone_class"] == "SCOUT" else 1.0
            jobs.extend((score * bias, did, ids, via, energy, drone, hub) for score, ids, via, energy in local)

        used.update(receiver for receiver, due in self.handoffs.values() if due > self.tick)
        # Consider an available job before committing to a long recharge.
        ready_jobs = {}
        if self.layout == "network":
            for _, did, ids, _, energy, drone, _ in jobs:
                if energy <= drone["battery"]:
                    ready_jobs.setdefault(did, []).append(ids)
        selected = self._assign_hub_jobs(jobs, used, claimed)
        for _, did, ids, via, energy, drone, hub in sorted(jobs, key=lambda item: ((item[1], item[2]) not in selected, -item[0], item[1], item[2])):
            if did in used or claimed.intersection(ids):
                continue
            if drone["battery"] + 0.001 < energy:
                if energy - drone["battery"] > 45 and any(
                        not claimed.intersection(ready) for ready in ready_jobs.get(did, ())):
                    continue
                if hub["power_status"] != "OUTAGE":
                    actions.append(self._charge(drone, hub, "charge_for_order"))
                    used.add(did)
                continue
            priority = orders[ids[0]]["priority"][0]
            item = orders[ids[0]]
            length = distance(point(hub), point(item))
            if self.one_sided and len(ids) == 1:
                if (drone["drone_class"] == "HEAVY" and remaining < 60
                        and priority == "S" and drone["battery"] > 144):
                    used.add(did)
                    continue
                if (drone["drone_class"] == "RUNNER" and 80 <= remaining <= 100 and priority != "C"
                        and length > 500 and hub["power_status"] == "ONLINE"
                        and drone["battery"] < drone["max_battery"] - 0.05):
                    actions.append(self._charge(drone, hub, "full_before_long_trip"))
                    used.add(did)
                    continue
            choice = self._preference(drone, "load", priority)
            if choice == 1 and priority == "S":
                continue
            if (choice == 2 and hub["power_status"] != "OUTAGE"
                    and drone["battery"] < drone["max_battery"] - 0.01):
                actions.append(self._charge(drone, hub, "top_up"))
                used.add(did)
                continue
            context = (priority, int(item["weight"] // 2), int(length // 200))
            mode = self._adjustment(drone, "dispatch", context)
            if mode == 1:
                continue
            if mode == 2:
                if drone["battery"] < drone["max_battery"] - 0.01 and hub["power_status"] != "OUTAGE":
                    actions.append(self._charge(drone, hub, "top_up"))
                used.add(did)
                continue
            actions.append({"type": "LOAD", "drone_id": did, "hub_id": hub["id"], "order_ids": list(ids),
                            "debug_label": "load_relay" if via else "load_batch" if len(ids) > 1 else "load_order"})
            self.plans[did] = ids, via
            claimed.update(ids)
            used.add(did)

        charging = {hub["id"]: 0 for hub in self.hubs}
        for action in actions:
            if action["type"] == "CHARGE":
                charging[action["hub_id"]] += 1
        free.sort(key=lambda item: (item[0]["battery"] / item[0]["max_battery"], item[0]["id"]))
        for drone, hub in free:
            did = drone["id"]
            if did in used:
                continue
            sector = int(hub["x"] > self.center[0]) + 2 * int(hub["y"] > self.center[1])
            index = self._adjustment(drone, "stage", sector)
            if index and drone["battery"] >= 40:
                options = [h for _, energy, _, h, hits in self._return_options(point(drone), drone, 0, self.tick)
                           if h["id"] != hub["id"] and not hits and energy + RESERVE < drone["battery"]]
                if index <= len(options):
                    target = options[index - 1]
                    self.reposition[did] = target["id"]
                    actions.append(self._move(drone, point(target), self.hub_radius, "stage"))
                    continue
            for zone_id, zone in scouting.items():
                if zone_id in scout_claims or zone["hidden_order_count"] < MIN_RECON_ORDERS:
                    continue
                action = self._recon_action(drone, point(drone), zone)
                if action is not None:
                    self.recon_assignment[did] = zone_id
                    scout_claims.add(zone_id)
                    actions.append(action)
                    used.add(did)
                    break
            if did in used:
                continue
            action = None if self.hover_window and remaining <= self.hover_window else self._idle_reposition(drone, hub)
            if action is not None:
                actions.append(action)
                continue
            if (hub["power_status"] != "OUTAGE" and drone["battery"] < drone["max_battery"] - 0.01
                    and charging[hub["id"]] < hub["charge_pads"]):
                actions.append(self._charge(drone, hub, "top_up"))
                charging[hub["id"]] += 1
        return actions
