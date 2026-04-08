import numpy as np

def extract_features(points):

    points = np.array(points)

    x = points[:, 0]
    y = points[:, 1]

    # Movement differences
    dx = np.diff(x)
    dy = np.diff(y)

    # Path distance
    distances = np.sqrt(dx**2 + dy**2)
    path_length = np.sum(distances)

    # Bounding box
    width = np.max(x) - np.min(x)
    height = np.max(y) - np.min(y)

    # Start-End distance
    start_end = np.linalg.norm(points[0] - points[-1])

    # Shape ratio
    ratio = width / (height + 1e-5)

    # Statistics
    mean_x = np.mean(x)
    mean_y = np.mean(y)

    std_x = np.std(x)
    std_y = np.std(y)

    # Curvature
    angles = np.arctan2(dy, dx)
    curvature = np.sum(np.abs(np.diff(angles)))

    return [
        path_length,
        width,
        height,
        ratio,
        start_end,
        mean_x,
        mean_y,
        std_x,
        std_y,
        curvature
    ]