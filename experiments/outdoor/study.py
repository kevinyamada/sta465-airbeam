"""Reproduce development scores, fit the optional all-class model and verify its CSV interface."""
from inputs import run as fetch
from compare import run as compare
from routing import run as route
from candidate import train, verify


if __name__=="__main__":
    fetch()
    compare()
    route()
    train()
    verify()
