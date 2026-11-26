import pytest

from propscout.names import player_key


@pytest.mark.parametrize("a,b", [
    ("Antetokounmpo,Giannis", "Giannis Antetokounmpo"),
    ("Antetokounmpo, Giannis", "Giannis Antetokounmpo"),
    ("Carey Jr., Vernon", "Vernon Carey Jr."),
    ("Butler III, Jimmy", "Jimmy Butler"),
    ("Nikola Jokić", "Nikola Jokic"),
    ("Tomlin, Nae'Qwan", "Nae'Qwan Tomlin"),
])
def test_same_player(a, b):
    assert player_key(a) == player_key(b)


def test_different_players():
    assert player_key("Jalen Williams") != player_key("Jaylin Williams")
