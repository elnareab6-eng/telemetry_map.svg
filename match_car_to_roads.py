import re
import math
import struct
from pathlib import Path

folder = Path(r"D:\GAMES\Arizona Games Launcher\bin\arizona\data\Paths")
log_path = Path(r"D:\GAMES\Arizona Games Launcher\bin\arizona\moonloader\ArizonaAITaxi_telemetry.txt")

if not log_path.exists():
    raise FileNotFoundError("Не найден файл телеметрии")

# Загружаем автомобильные узлы
nodes = []

for area in range(64):
    path = folder / f"NODES{area}.DAT"
    if not path.exists():
        continue

    raw = path.read_bytes()
    total, cars, peds, navi, links = struct.unpack_from("<5I", raw, 0)

    for i in range(min(cars, total)):
        off = 20 + i * 28
        x, y, z = struct.unpack_from("<hhh", raw, off + 8)
        group = raw[off + 23]

        nodes.append((x / 8, y / 8, z / 8, area, i, group))

print("Загружено автомобильных узлов:", len(nodes))

# Читаем координаты автомобиля
text = log_path.read_text(encoding="utf-8", errors="replace")
pattern = r"CAR X=([-0-9.]+) Y=([-0-9.]+) Z=([-0-9.]+) HEADING=([-0-9.]+)"

samples = []
for match in re.finditer(pattern, text):
    x, y, z, heading = map(float, match.groups())

    # Исключаем специальное пространство с высотой около 1491
    if z < 500:
        samples.append((x, y, z, heading))

if not samples:
    raise ValueError("Не найдены координаты автомобиля в обычном мире")

# Убираем подряд повторяющиеся координаты
filtered = []
for p in samples:
    if not filtered or math.dist(p[:3], filtered[-1][:3]) > 2:
        filtered.append(p)

print("Всего автомобильных измерений:", len(samples))
print("Уникальных точек после фильтрации:", len(filtered))

print("\n========== БЛИЖАЙШИЕ УЗЛЫ ==========")

for index, (x, y, z, heading) in enumerate(filtered):
    nearest = sorted(
        nodes,
        key=lambda n: (n[0] - x)**2 + (n[1] - y)**2
    )[:3]

    print(f"\nТочка {index + 1}: X={x:.2f} Y={y:.2f} Z={z:.2f}")
    print(f"Heading автомобиля: {heading:.2f}")

    for rank, n in enumerate(nearest, 1):
        distance = math.hypot(n[0] - x, n[1] - y)
        dz = abs(n[2] - z)
        print(
            f"  #{rank}: Area {n[3]} Node {n[4]} "
            f"Group {n[5]} | XY={distance:.2f} м | dZ={dz:.2f} м"
        )

