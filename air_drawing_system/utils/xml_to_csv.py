import os
import xml.etree.ElementTree as ET
import pandas as pd

input_folder = "xml_logs"
output_folder = "../dataset/public"

os.makedirs(output_folder, exist_ok=True)

for root, dirs, files in os.walk(input_folder):

    for file in files:

        if file.endswith(".xml"):

            path = os.path.join(root, file)

            tree = ET.parse(path)
            root_xml = tree.getroot()

            gesture = root_xml.attrib.get("Name", "gesture")

            points = []

            for p in root_xml.findall("Point"):
                x = int(p.attrib["X"])
                y = int(p.attrib["Y"])
                points.append([x, y])

            df = pd.DataFrame(points, columns=["x", "y"])

            folder = os.path.join(output_folder, gesture)
            os.makedirs(folder, exist_ok=True)

            df.to_csv(os.path.join(folder, file.replace(".xml", ".csv")), index=False)

print("Public dataset converted")
