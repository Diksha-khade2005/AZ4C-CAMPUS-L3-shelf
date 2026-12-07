# """Part B: turn the detections into a restock list the store team can act on."""
# from __future__ import annotations


# def restock(detections_by_image: dict[str, list[dict]], planogram: dict[str, dict]) -> list[str]:
#     """The restock list for a set of shelf photos.

#     detections_by_image: {"shelf_0001.jpg": [what detect() returned for that photo], ...}
#     planogram: as in data/shelves/planogram.json:
#         {"shelf_0001.jpg": {"location": "Aisle 1, bay 1", "shelves": [
#             {"shelf": 1, "y1": 11, "y2": 113, "sections": [{"x1": 0, "x2": 210, "product": "Cereal"}, ...]},
#             ...]}}

#     Count the gaps: detections with label "gap" and score >= 0.5. A gap belongs to the shelf where
#     y1 <= the centre y of its box < y2, and to the section where x1 <= the centre x of its box < x2.
#     For every section with at least one gap, write one line:
#         "Aisle 1, bay 1, shelf 2: 3 gaps, restock Biscuits"     ("1 gap" when there is only one)
#     Lines go photo by photo in planogram order, then shelf 1 (the top) first, then sections left to right.
#     """
#     raise NotImplementedError



def restock(detections_by_image: dict[str, list[dict]],
            planogram: dict[str, dict]) -> list[str]:
    """
    Generate a restock list using detected gaps and the planogram.
    """

    result = []

    # Process photos in planogram order
    for image_name, photo_plan in planogram.items():

        detections = detections_by_image.get(image_name, [])

        location = photo_plan["location"]
        shelves = photo_plan["shelves"]

        # Process shelves from top to bottom
        for shelf in shelves:

            shelf_number = shelf["shelf"]
            y1 = shelf["y1"]
            y2 = shelf["y2"]

            # Store gap counts for each section
            section_counts = [0] * len(shelf["sections"])

            # Check every detection
            for detection in detections:

                if detection.get("label") != "gap":
                    continue

                score = detection.get("score", 0)

                # Ignore low-confidence detections
                if score < 0.5:
                    continue

                box = detection["box"]

                x1, box_y1, x2, box_y2 = box

                # Calculate centre of gap
                center_x = (x1 + x2) / 2
                center_y = (box_y1 + box_y2) / 2

                # Check whether gap belongs to this shelf
                if not (y1 <= center_y < y2):
                    continue

                # Find the section containing this gap
                for index, section in enumerate(shelf["sections"]):

                    sx1 = section["x1"]
                    sx2 = section["x2"]

                    if sx1 <= center_x < sx2:
                        section_counts[index] += 1
                        break

            # Generate restock lines in left-to-right order
            for index, count in enumerate(section_counts):

                if count == 0:
                    continue

                section = shelf["sections"][index]
                product = section["product"]

                gap_word = "gap" if count == 1 else "gaps"

                line = (
                    f"{location}, shelf {shelf_number}: "
                    f"{count} {gap_word}, restock {product}"
                )

                result.append(line)

    return result
