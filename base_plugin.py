"""
Base class for all FitProjection game plugins.
Subclass this and name your class 'Plugin' so the engine auto-discovers it.
"""
from abc import ABC, abstractmethod


class BasePlugin(ABC):
    name: str = "Unnamed Game"
    description: str = ""

    def __init__(self, engine):
        self.engine = engine  # access engine.draw_*, engine.play_*, engine.cam_to_proj

    def on_start(self):
        """Called once when the game begins."""
        pass

    @abstractmethod
    def on_pose_update(self, pose_data):
        """Called every frame with the latest PoseData."""
        pass

    @abstractmethod
    def on_frame_render(self, canvas):
        """Called every frame to draw onto the projection canvas (numpy BGR image)."""
        pass

    def on_end(self):
        """Called when the game ends."""
        pass
