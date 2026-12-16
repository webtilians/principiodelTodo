"""R2-F: a text-only English boundary probe, with no access to gold labels."""
import re

# Preserve offsets and assign the separator to the following unit.
# Avoid blanket splits on commas in lists, dates and numbers.
JOIN = re.compile(
    r",\s+(?=(?:and|but|so|yet|while|whereas|since|because|though|although|"
    r"which|when|then|as|if|unless|plus|or|I|we|you|they|my|our|it|that|this)\b)"
    r"|\s+(?=(?:and|but|yet|then)\s+(?:\w+ly\s+)?"
    r"(?:[a-z]+(?:ed|ing)|need|want|have|has|plan|can|will|must|might|should|"
    r"I|we|you|they|my|our|it|that|this|the\s+\w+\s+(?:is|was|will))\b)"
    r"|\s+(?=(?:because|although|whereas|while|unless)\b)"
    r"|\s+[—–]\s+", re.I)


def split(text, a, b):
    if not 0 <= a < b <= len(text):
        raise ValueError("invalid parent")
    points = [a]
    for match in JOIN.finditer(text, a, b):
        pos = match.start()
        if text[points[-1]:pos].strip() and text[match.end():b].strip():
            points.append(pos)
    return list(zip(points, points[1:] + [b]))


def units(packet, fine):
    result = []
    for k, (i, a, b) in enumerate(packet["spans"]):
        text = packet["turns"][i]
        for x, y in (split(text, a, b) if fine else [(a, b)]):
            result.append((k, i, x, y, text[x:y]))
    return result
