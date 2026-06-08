from dataclasses import dataclass, field


@dataclass
class BSplineCurve:
    """Data model compatible with DUTMod/DISCO B-Spline curve files."""

    unum: int = 0
    udegree: int = 0
    uknot_type: int = 1
    uknot: list[float] = field(default_factory=list)
    p4: list[float] = field(default_factory=list)
    point_flags: list[int] = field(default_factory=list)

    def __post_init__(self) -> None:
        if self.unum > 0 and not self.uknot:
            self.uknot = [0.0] * (self.unum + self.udegree + 1)
        if self.unum > 0 and not self.p4:
            self.p4 = [0.0] * (self.unum * 4)
        if self.unum > 0 and not self.point_flags:
            self.point_flags = [0] * self.unum

    def get_x(self, i: int) -> float:
        return self.p4[i * 4]

    def get_y(self, i: int) -> float:
        return self.p4[i * 4 + 1]

    def get_z(self, i: int) -> float:
        return self.p4[i * 4 + 2]

    def get_w(self, i: int) -> float:
        return self.p4[i * 4 + 3]

    def set_point(self, i: int, x: float, y: float, z: float, w: float) -> None:
        self.p4[i * 4] = x
        self.p4[i * 4 + 1] = y
        self.p4[i * 4 + 2] = z
        self.p4[i * 4 + 3] = w

    def __str__(self) -> str:
        lines = [
            f"BSplineCurve[Unum={self.unum}, Udegree={self.udegree}, "
            f"knotSize={len(self.uknot)}]"
        ]
        for i in range(self.unum):
            lines.append(
                f"  P[{i}] = ({self.get_x(i):.5f}, {self.get_y(i):.5f}, "
                f"{self.get_z(i):.5f}, w={self.get_w(i):.2f})"
            )
        return "\n".join(lines)

