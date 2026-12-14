"""Formula racing driver v6: v5 pace/wet traffic + v3 scheduled pit with early damage exit."""

from collections import deque
import math


def clip(value, low, high):
    return max(low, min(high, value))


def wrap_angle(angle):
    return math.atan2(math.sin(angle), math.cos(angle))


class TrackPreview:
    def __init__(self):
        self.samples = deque()
        self.previous = None

    def local_curvature(self, car, rows, lookahead):
        distance = car["distance"]
        samples = self.samples
        road_heading = car["yaw"] - car["heading_error"]
        first_distance, first_curve = rows[0][:2]
        if first_distance <= 0.0:
            return first_curve, first_curve
        current = first_curve
        if len(rows) > 1 and rows[1][0] > first_distance:
            second_distance, second_curve = rows[1][:2]
            slope = (second_curve - first_curve) / (second_distance - first_distance)
            current -= clip(first_distance * slope, -0.025, 0.025)
        if self.previous is not None:
            last_distance, last_heading = self.previous
            travelled = distance - last_distance
            if travelled < -0.5 or travelled > 20.0:
                samples.clear()
            elif travelled >= 0.15:
                current = wrap_angle(road_heading - last_heading) / travelled
        self.previous = distance, road_heading

        # The first preview is 15 m ahead. Older previews cover the road under the car.
        sample_at = distance + first_distance
        if not samples or sample_at - samples[-1][0] >= 0.3:
            samples.append((sample_at, first_curve))
        while len(samples) > 1 and samples[1][0] <= distance:
            samples.popleft()
        near = current + (first_curve - current) * lookahead / first_distance
        if samples[0][0] <= distance and len(samples) > 1:
            first, second = samples[0], samples[1]
            current = self.interpolate(distance, first, second)
            point = distance + lookahead
            for next_sample in samples:
                if next_sample[0] >= point:
                    near = self.interpolate(point, first, next_sample)
                    break
                first = next_sample
            else:
                near = first_curve
        return clip(current, -0.12, 0.12), clip(near, -0.12, 0.12)

    @staticmethod
    def interpolate(point, first, second):
        if second[0] == first[0]:
            return first[1]
        fraction = clip((point - first[0]) / (second[0] - first[0]), 0.0, 1.0)
        return first[1] + fraction * (second[1] - first[1])


def tyre_grip(car, wetness):
    wear = max(car["tyre_wear"])
    temperature = sum(car["tyre_temp_c"]) / len(car["tyre_temp_c"])
    temperature_factor = 1.0 - clip((65.0 - temperature) * 0.004, 0.0, 0.19)
    temperature_factor -= clip((temperature - 108.0) * 0.005, 0.0, 0.17)
    compound_factor = {"soft": 1.0, "medium": 0.96, "hard": 0.92}.get(car["compound"], 1.0)
    return (1.0 - 0.55 * wetness) * (1.0 - 0.40 * wear) * temperature_factor * compound_factor


def plan_speed(car, rows, current, near, lookahead, grip):
    # From v5: higher cornering limit, stronger braking model, higher top speed.
    speed = car["speed_mps"]
    lateral_limit = 15.0 * grip
    braking = max(4.5, 9.5 * grip + 9.81 * min(0.0, rows[0][2]))
    margin = 4.0 + 0.18 * speed
    target_squared = 78.0 ** 2
    for distance, curve in rows_and_local_curvature(rows, current, near, lookahead):
        # Leave the distance needed to build brake pressure before the corner.
        braking_distance = max(0.0, distance - margin)
        corner_squared = lateral_limit / max(abs(curve) - 0.0006, 0.0001)
        target_squared = min(target_squared, corner_squared + 2.0 * braking * braking_distance)
    return math.sqrt(target_squared), lateral_limit


def rows_and_local_curvature(rows, current, near, lookahead):
    yield 0.0, current
    yield lookahead, near
    for row in rows:
        yield row[0], row[1]


def road_clear(rivals, n, lane, speed, wetness=0.0):
    # From v5: wetness-scaled clearance buffers.
    for rival in rivals:
        gap = rival["gap_m"]
        closing = speed - rival["speed_mps"]
        rear_buffer = 14.0 + 8.0 * wetness + max(0.0, -closing) * 1.3
        front_buffer = 30.0 + 20.0 * wetness
        lateral_buffer = 3.0 + 0.4 * wetness
        if -rear_buffer < gap < front_buffer and abs(n + rival["dn"] - lane) < lateral_buffer:
            return False
    return True


def choose_pit(observation):
    # Hybrid: v3 mid-race schedule + v5 earlier damage/temp emergency exit.
    car = observation["self"]
    compound = "hard" if car["compound"] == "medium" else "medium"
    laps = observation["laps_total"]
    if observation["phase"] != "race" or laps < 2:
        return False, compound
    # The pit entry is late in the lap and the exit can be past the timing line.
    scheduled = car["pit_stops"] == 0 and max(0, laps // 2 - 1) <= car["lap"] < laps - 1
    damaged_tyres = max(car["tyre_wear"]) > 0.60 or max(car["tyre_temp_c"]) > 135.0
    laps_remaining = laps - car["distance"] / observation["track_length_m"]
    return scheduled or (damaged_tyres and laps_remaining > 1.2), compound


class Driver:
    def __init__(self):
        self.phase = None
        self.last_time = None
        self.last_steer = 0.0
        self.preview = TrackPreview()
        self.offset = 0.0
        self.pass_seat = None
        self.pass_lane = 0.0
        self.pass_deadline = 0.0
        self.recovering = False

    def traffic(self, observation, target, curve, slip, wetness, dt):
        # From v5: stricter wet overtaking + wetness-aware following.
        car = observation["self"]
        rows = observation["preview"]["rows"]
        speed, n = car["speed_mps"], car["n"]
        rivals = [rival for rival in observation["rivals"] if rival["status"] == "racing"]
        straight_distance = next((row[0] for row in rows if abs(row[1]) >= 0.004), rows[-1][0])
        straight = abs(curve) < 0.0035 and straight_distance > 90.0
        passing = next((rival for rival in rivals if rival["seat"] == self.pass_seat), None)
        if passing is None or self.recovering or passing["gap_m"] < -11.0:
            self.pass_seat = None
            self.pass_lane = 0.0
        elif passing["gap_m"] > 13.0 and (straight_distance < 55.0 or observation["time"] > self.pass_deadline):
            self.pass_seat = None
            self.pass_lane = 0.0

        leaders = [rival for rival in rivals if rival["gap_m"] > 0.0 and abs(rival["dn"]) < 2.8]
        leader = min(leaders, key=lambda rival: rival["gap_m"], default=None)
        if self.pass_seat is None and leader is not None and straight and not self.recovering:
            enough_room = 16.0 < leader["gap_m"] < 48.0 and wetness < 0.15
            advantage = min(target, speed + 9.0) - leader["speed_mps"]
            pass_time = (leader["gap_m"] + 11.0) / max(advantage, 1.0)
            can_close = advantage > 4.0 and straight_distance > max(speed, 22.0) * (pass_time + 0.6)
            if enough_room and can_close and abs(slip) < 0.07 and abs(car["heading_error"]) < 0.13:
                left = min(row[3] for row in rows[:6])
                right = min(row[4] for row in rows[:6])
                leader_n = n + leader["dn"]
                lanes = (leader_n - 3.3, leader_n + 3.3)
                for lane in sorted(lanes, key=lambda value: abs(value - n)):
                    if -0.52 * right <= lane <= 0.52 * left and road_clear(rivals, n, lane, speed, wetness):
                        self.pass_seat = leader["seat"]
                        self.pass_lane = lane
                        self.pass_deadline = observation["time"] + pass_time + 2.0
                        break

        lane = self.pass_lane
        if self.pass_seat is None and not self.recovering and not road_clear(rivals, n, 0.0, speed, wetness):
            lane = self.offset
        self.offset += clip(lane - self.offset, -1.8 * dt, 1.8 * dt)
        if abs(lane - self.offset) > 0.35:
            target = min(target, 49.0)

        urgent = False
        for rival in leaders:
            gap = rival["gap_m"]
            closing = speed - rival["speed_mps"]
            if gap > 22.0 and closing <= 0.0:
                continue
            # Leave a larger time gap in rain and begin braking before close contact.
            desired_gap = 7.0 + 0.42 * speed + 12.0 * wetness
            following_speed = rival["speed_mps"] + 0.62 * (gap - desired_gap)
            closure_distance = max(0.0, gap - 10.0 - 6.0 * wetness)
            approach_factor = 17.0 - 4.0 * wetness
            approach_speed = rival["speed_mps"] + math.sqrt(approach_factor * closure_distance)
            target = min(target, max(0.0, following_speed), approach_speed)
            urgent_threshold = 4.0 - 1.5 * wetness
            urgent_factor = 20.0 - 4.0 * wetness
            urgent |= closing > urgent_threshold and closing ** 2 > urgent_factor * closure_distance
        return target, urgent

    def act(self, observation):
        car = observation["self"]
        phase = observation["phase"]
        time = observation["time"]
        if self.phase != phase or (self.last_time is not None and time < self.last_time):
            self.__init__()
            self.phase = phase
        dt = 1.0 / 30.0 if self.last_time is None else clip(time - self.last_time, 1.0 / 60.0, 0.12)
        self.last_time = time
        if car["pit_state"]:
            if self.preview.previous is not None:
                self.__init__()
                self.phase, self.last_time = phase, time
            return self.action(0.0, 0.0, 0.0, False, False, "medium")

        rows = observation["preview"]["rows"]
        wetness = observation["weather"]["track_wetness"]
        speed, n = car["speed_mps"], car["n"]
        heading = wrap_angle(car["heading_error"])
        slip = math.atan2(car["vy"], max(2.0, car["vx"]))
        lookahead = min(rows[0][0] * 0.75, 0.12 * speed)
        curve, near = self.preview.local_curvature(car, rows, lookahead)
        grip = tyre_grip(car, wetness)
        target, lateral_limit = plan_speed(car, rows, curve, near, lookahead, grip)

        width = rows[0][3] if n >= 0.0 else rows[0][4]
        course_error = wrap_angle(heading + slip)
        lateral_speed = speed * math.sin(course_error)
        projected_n = n + 0.45 * lateral_speed
        yaw_target = speed * curve / clip(1.0 - n * curve, 0.78, 1.22)
        yaw_error = car["yaw_rate"] - yaw_target
        slip_limit = 0.12 + 0.55 * abs(curve)
        unstable = abs(slip) > slip_limit or abs(yaw_error) > 0.80 or abs(course_error) > 0.37
        near_edge = abs(n) > width - 1.0 or abs(projected_n) > width - 0.6
        settled = abs(slip) < 0.07 and abs(yaw_error) < 0.33 and abs(course_error) < 0.17
        self.recovering = unstable or near_edge or (self.recovering and not settled)
        target, urgent = self.traffic(observation, target, curve, slip, wetness, dt)
        if self.recovering:
            recovery_speed = clip(38.0 - 52.0 * abs(slip) - 14.0 * abs(course_error), 8.0, 32.0)
            target = min(target, recovery_speed)
        if car["fuel_kg"] < 5.0:
            target = min(target, 27.0)

        desired_course = math.atan2(self.offset - n, max(6.0, 0.64 * speed))
        feedforward_curve = (0.55 * curve + 0.45 * near) / clip(1.0 - n * curve, 0.78, 1.22)
        feedforward = math.atan(3.5 * feedforward_curve)
        heading_gain = clip(12.5 / (speed + 3.0), 0.18, 0.68)
        heading_correction = wrap_angle(desired_course - heading - 0.45 * slip)
        wheel_angle = feedforward + heading_gain * heading_correction - 0.105 * yaw_error
        # Give yaw and slip priority once the rear has started to rotate.
        countersteer = feedforward - 0.18 * yaw_error + 0.30 * slip
        countersteer_weight = clip((abs(slip) - 0.07 - 0.4 * abs(curve)) / 0.15, 0.0, 1.0)
        wheel_angle += countersteer_weight * (countersteer - wheel_angle)
        wheel_limit = clip(0.035 + 92.0 / max(speed, 12.0) ** 2, 0.064, 0.30)
        if self.recovering:
            wheel_limit = min(0.30, wheel_limit + 0.04)
        desired_steer = clip(wheel_angle, -wheel_limit, wheel_limit) / 0.30
        steer_step = (7.0 if self.recovering else 4.0) * dt
        steer = clip(desired_steer, self.last_steer - steer_step, self.last_steer + steer_step)
        self.last_steer = steer

        error = target - speed
        lateral_load = speed ** 2 * max(abs(curve), abs(near)) / lateral_limit
        throttle = clip(0.24 * error, 0.0, 1.0) * clip(1.12 - 0.62 * lateral_load, 0.25, 1.0)
        if self.recovering:
            throttle = min(throttle, 0.32 if abs(heading) < 0.65 else 0.18)
        elif car["rear_sliding"]:
            throttle *= clip(1.0 - 3.5 * abs(slip), 0.35, 1.0)
        brake_limit = clip(0.60 - 0.29 * lateral_load, 0.20, 0.60)
        if abs(slip) > slip_limit:
            brake_limit = min(brake_limit, 0.13)
        elif urgent:
            brake_limit = max(brake_limit, clip(0.98 - 0.32 * lateral_load, 0.50, 0.98))
        brake = clip((-error - 0.15) * 0.065, 0.0, brake_limit)
        if car["fuel_kg"] < 5.0:
            throttle = min(throttle, 0.65)

        boost = (not self.recovering and throttle > 0.65 and speed > 22.0
                 and abs(n - self.offset) < 0.65 and car["ers_soc_mj"] > 1.1
                 and all(abs(row[1]) < 0.0025 for row in rows[:6]))
        pit, compound = choose_pit(observation)
        return self.action(throttle, brake, steer, boost, bool(pit), compound)

    @staticmethod
    def action(throttle, brake, steer, boost, pit, compound):
        return {
            "throttle": throttle,
            "brake": brake,
            "steer": steer,
            "ers_mode": 2 if boost else 1,
            "aero_mode": 0,
            "pit_request": pit,
            "pit_compound": compound,
        }


_driver = Driver()


def init(context):
    global _driver
    _driver = Driver()


def act(observation):
    return _driver.act(observation)
