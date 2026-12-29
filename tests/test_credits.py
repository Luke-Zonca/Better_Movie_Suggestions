from recommender.credits import Credits, load_credits, people_in, store_credits


def person(number, rank="normal"):
    return {"rank": rank, "mainsnak": {"datavalue": {"value": {"numeric-id": number}}}}


def test_people_in_keeps_the_order():
    unknown = {"rank": "normal", "mainsnak": {"snaktype": "somevalue"}}
    cast = [person(9), person(8, "deprecated"), unknown, person(9), person(3), person(5)]
    assert people_in({"P161": cast}, "P161", 2) == [9, 3]
    assert people_in({}, "P161", 2) == []


def test_store_and_load(conn):
    assert load_credits(conn) == {}
    for _ in range(2):
        store_credits(conn, {1: Credits("John Lasseter", "Tom Hanks, Tim Allen")})
    assert load_credits(conn) == {1: Credits("John Lasseter", "Tom Hanks, Tim Allen")}
