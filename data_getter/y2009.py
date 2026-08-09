import pandas as pd
from data_getter.utils import read_query_to_reldoc_chunks_map, read_topics_xml

q_d_pairs_2009 = pd.read_csv("./data/rel_q_d_pairs_2009.tsv", sep="\t")
topics_2009 = read_topics_xml("./data/2009-topics.xml")
chunks_map_2009 = read_query_to_reldoc_chunks_map("./data/inex2009.qrels")
