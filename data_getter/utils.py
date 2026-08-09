import xml.etree.ElementTree as ET
from collections import defaultdict


def read_topics_xml(xml_path):
    tree = ET.parse(xml_path)
    root = tree.getroot()

    topics = {}
    for topic in root.findall("topic"):
        qid = topic.get("id")
        topics[qid] = {
            "title": topic.findtext("title", "").strip(),
            "desc": topic.findtext("description", "").strip(),
            "narr": topic.findtext("narrative", "").strip(),
        }
    return topics


def read_query_to_reldoc_chunks_map(qrel_path):
    chunks_map = defaultdict(dict)
    with open(qrel_path, "r") as f:
        for line in f:
            parts = line.split()
            qid = parts[0]
            docid = parts[2]
            rel = int(parts[3])

            if rel > 0:
                chunks_map[qid][docid] = " ".join(parts[6:])
    return chunks_map
