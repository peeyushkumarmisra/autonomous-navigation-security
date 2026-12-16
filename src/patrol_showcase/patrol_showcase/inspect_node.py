#!/usr/bin/env python3
"""
inspect_node.py
What:  Step C4. Answers the planner's question "can this machine be trusted?" with Part A's
       detectors, and shows the answer in RViz. Sometimes the trickster has faked the data first.
Core:  to_markers
Shell: InspectNode, main
"""

import csv
from dataclasses import fields
from pathlib import Path

import numpy as np
import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.parameter import Parameter
from rclpy.qos import DurabilityPolicy, QoSProfile
from sensor_msgs.msg import Image
from visualization_msgs.msg import Marker, MarkerArray

from core.config import RESULTS_DIR
from navigate.maps.grid_map import Asset
from navigate.maps.mapfile import cell_to_xy, load_map
from navigate.params import load_map_params
from patrol_interfaces.srv import Inspect
from patrol_showcase.startup import load_inspector, read_images
from patrol_showcase.visit import ATTACKS, Archive, VisitSettings, judge, tamper

LOG_FILE = RESULTS_DIR / "c4_patrol.csv"
PARAMETER_TYPES = {int: Parameter.Type.INTEGER, float: Parameter.Type.DOUBLE}
# red, green, blue from 0 to 1
WAITING, TRUSTED, SUSPICIOUS = (0.6, 0.6, 0.6), (0.0, 0.7, 0.3), (0.9, 0.1, 0.1)
BLACK = (0.0, 0.0, 0.0)
DISC_M, DISC_HEIGHT_M, TEXT_M, TEXT_HEIGHT_M = 0.5, 0.02, 0.25, 1.2


def to_markers(
    number: int, asset: Asset, spot: tuple[float, float], colour: tuple[float, float, float]
) -> list[Marker]:
    """
    Purpose:    A coloured disc where the robot stands, and the machine's name above it.
    Input:      number, int, keeps the markers of different machines apart.
                asset, Asset.
                spot, (x, y) floats, metres in the map frame.
                colour, red, green and blue from 0 to 1.
    Output:     two Markers.
    Complexity: O(1) time, O(1) memory.
    Hazards:    The same number again replaces the old markers; that is how the colour changes.
    """
    shapes = [
        ("disc", Marker.CYLINDER, (DISC_M, DISC_M, DISC_HEIGHT_M), 0.0, colour, ""),
        (
            "name",
            Marker.TEXT_VIEW_FACING,
            (0.0, 0.0, TEXT_M),
            TEXT_HEIGHT_M,
            BLACK,
            str(asset.unit),
        ),
    ]
    markers = []
    for group, shape, size, height, paint, text in shapes:
        marker = Marker(ns=group, id=number, type=shape, action=Marker.ADD, text=text)
        marker.header.frame_id = "map"
        marker.pose.position.x, marker.pose.position.y = spot
        marker.pose.position.z = height
        marker.pose.orientation.w = 1.0
        marker.scale.x, marker.scale.y, marker.scale.z = size
        marker.color.r, marker.color.g, marker.color.b = paint
        marker.color.a = 1.0
        markers.append(marker)
    return markers


class InspectNode(Node):
    """Offers the service "inspect" and keeps a log of what really happened."""

    def __init__(self) -> None:
        """
        Purpose:    Loads everything first, so an answer takes a fraction of a second.
        Input:      ROS parameters map_file and the fields of VisitSettings.
        Output:     None.
        Complexity: O(images) time, seconds; minutes when the pictures are new.
        Hazards:    FileNotFoundError without the dataset or without MODELS/.
        """
        super().__init__("inspect_node")
        self.get_logger().info("loading detectors and test data, the first time takes minutes")
        # patrol.launch.py hands over the numbers from params.yaml
        settings = {
            field.name: self.declare_parameter(field.name, PARAMETER_TYPES[field.type]).value
            for field in fields(VisitSettings)
        }
        self.settings = VisitSettings(**settings)
        self.rng = np.random.default_rng(self.settings.seed)
        records = read_images()
        self.inspector = load_inspector(records)
        self.archive = Archive("test", self.settings, records)

        map_file = self.declare_parameter("map_file", Parameter.Type.STRING).value
        grid, cell_size_m = load_map(Path(map_file)), load_map_params().cell_size_m
        self.machines = {
            str(asset.unit): (number, asset, cell_to_xy(asset.cell, grid.size, cell_size_m))
            for number, asset in enumerate(grid.assets)
        }
        # TRANSIENT_LOCAL: RViz gets the last message even when it opens later
        late = QoSProfile(
            depth=len(self.machines) + 1, durability=DurabilityPolicy.TRANSIENT_LOCAL
        )
        self.markers = self.create_publisher(MarkerArray, "machines", late)
        self.camera = self.create_publisher(Image, "machine_camera", late)
        grey = [m for machine in self.machines.values() for m in to_markers(*machine, WAITING)]
        self.markers.publish(MarkerArray(markers=grey))
        LOG_FILE.write_text("unit,really,trusted,reasons\n", encoding="utf-8")
        self.create_service(Inspect, "inspect", self.inspect)
        self.get_logger().info("ready to inspect")

    def inspect(self, request: Inspect.Request, response: Inspect.Response) -> Inspect.Response:
        """
        Purpose:    One visit: measure, perhaps fake, check, show, log.
        Input:      request, with the machine's name.
                    response, filled in here.
        Output:     response: trusted and the reasons why not.
        Complexity: one pass through Part A's detectors.
        Hazards:    KeyError when the machine isn't on this map.
        """
        machine = self.machines[request.unit]
        unit = machine[1].unit
        visit = self.archive.visit(unit, self.rng)
        if self.rng.random() < self.settings.attack_share:
            attack = ATTACKS[self.rng.integers(len(ATTACKS))]
            visit = tamper(visit, attack, self.archive, self.rng)
        verdict = self.inspector.inspect(
            request.unit, unit.asset_class.value, visit.readings, visit.frames
        )
        is_new = request.unit in self.archive.new_units
        response.trusted, response.reasons = judge(verdict, is_new, self.settings)

        colour = TRUSTED if response.trusted else SUSPICIOUS
        self.markers.publish(MarkerArray(markers=to_markers(*machine, colour)))
        self.show(visit.frames[-1])
        answer = "trusted" if response.trusted else f"SUSPICIOUS, {'; '.join(response.reasons)}"
        self.get_logger().info(f"{request.unit}: {answer} (really: {visit.attack})")
        with LOG_FILE.open("a", newline="", encoding="utf-8") as file:
            row = [request.unit, visit.attack, response.trusted, "; ".join(response.reasons)]
            csv.writer(file).writerow(row)
        return response

    def show(self, frame: np.ndarray) -> None:
        """
        Purpose:    Shows in RViz what the robot's camera saw.
        Input:      frame (h, w, 3) uint8, red, green, blue.
        Output:     None. Publishes machine_camera.
        Complexity: O(pixels) time and memory.
        Hazards:    none.
        """
        height, width, channels = frame.shape
        image = Image(height=height, width=width, encoding="rgb8", step=width * channels)
        image.header.frame_id = "map"
        image.data = frame.tobytes()
        self.camera.publish(image)


def main() -> None:
    """
    Purpose:    Runs the node until Ctrl+C.
    Input:      none.
    Output:     None.
    Complexity: none.
    Hazards:    none.
    """
    rclpy.init()
    node = InspectNode()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
