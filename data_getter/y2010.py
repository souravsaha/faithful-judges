import pandas as pd
from data_getter.utils import read_query_to_reldoc_chunks_map, read_topics_xml

q_d_pairs_2010 = pd.read_csv("./data/rel_q_d_pairs_2010.tsv", sep="\t")
topics_2010 = read_topics_xml("./data/2010-topics.xml")
chunks_map_2010 = read_query_to_reldoc_chunks_map("./data/inex2010.qrels")
