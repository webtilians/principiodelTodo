from observatory.ams_e5_infer_pair_dev import labels, partition_pairs, reciprocal
from observatory.ams_e5_rust_transfer_dev import ROWS


def test_generic_source_bucket_does_not_create_implicit_pairs():
    assert not partition_pairs(labels({"a":"all","b":"all","c":"all"}))
    assert partition_pairs(labels({"a":"doc","b":"doc","c":"other"}))=={("a","b")}


def test_reciprocal_pair_rejects_nonreciprocal_neighbour():
    a,b,c=ROWS[:3]
    assert partition_pairs(reciprocal((a,b,c),{a.rid:[1,0],b.rid:[1,0],c.rid:[0,1]}))=={tuple(sorted((a.rid,b.rid)))}
