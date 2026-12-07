from decimal import Decimal
import json
import subprocess
from types import SimpleNamespace

import pytest

import spend


def test_billing_prefers_gross_usage():
    assert spend.parse_billing('{"metered_cost":"5.43000","billed_cost":"0","adjustments":{"credits":"-5.43"}}') == Decimal("5.43")
    assert spend.parse_billing('{"summary":{"metered-cost-breakdown":{"cpu":"1.2","gpu":3.4}}}') == Decimal("4.6")
    assert spend.parse_billing('[{"billed_cost":"$0.54","adjustments":{"promo_credit":"-5.00"}}]') == Decimal("5.54")


def test_billing_admission_reserves_inflight_and_unbilled_receipts(tmp_path, monkeypatch):
    monkeypatch.setenv("MICROVLA_SPEND_LEDGER", str(tmp_path / "ledger.json"))
    actual = "5.43"

    def billing(command, **kwargs):
        assert command == ["modal", "billing", "summary", "--json"]
        return SimpleNamespace(stdout=json.dumps(dict(metered_cost=actual, billed_cost="0")))

    monkeypatch.setattr(subprocess, "run", billing)
    with spend.reserve(7., 1.5) as receipt:
        with pytest.raises(spend.SpendRefused, match="exceeds cap"):
            spend.check(7., .08)
        receipt(.7)
    assert spend.check(7.) == Decimal("6.305")
    actual = "5.80"
    assert spend.check(7.) == Decimal("6.305")
    actual = "6.40"
    assert spend.check(7.) == Decimal("6.40")
    with pytest.raises(RuntimeError, match="timeout"):
        with spend.reserve(7., .5):
            raise RuntimeError("timeout")
    assert spend.check(7.) == Decimal("6.90")
    actual = "0"  # Modal revised usage downwards: keep the higher ledger value
    assert spend.check(7.) == Decimal("6.90")


@pytest.mark.parametrize("failure", [subprocess.TimeoutExpired("modal", 25), ValueError("bad JSON")])
def test_billing_unavailable_refuses(tmp_path, monkeypatch, failure):
    monkeypatch.setenv("MICROVLA_SPEND_LEDGER", str(tmp_path / "ledger.json"))

    def billing(*_, **__):
        raise failure

    monkeypatch.setattr(subprocess, "run", billing)
    with pytest.raises(spend.SpendRefused, match="Cannot verify"):
        spend.check(25.5)
    assert not (tmp_path / "ledger.json").exists()
