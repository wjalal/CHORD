"""test_budget_window: one account capped at 16 h across all its jobs, no implicit reset."""

import pytest

from chord.cluster.budget import BudgetExceeded, BudgetLedger, JobRecord, Renewal


def test_ten_plus_four_allowed_with_warning():
    led = BudgetLedger()
    led.record(JobRecord("j1", "member_a", 10.0, status="completed"))
    d = led.check("member_a", 4.0)
    assert d.allowed and d.remaining_after == pytest.approx(2.0)
    assert any("14 h ceiling" in w for w in d.warnings)


def test_ten_plus_seven_rejected():
    led = BudgetLedger()
    led.record(JobRecord("j1", "member_a", 10.0, status="completed"))
    assert not led.check("member_a", 7.0).allowed
    with pytest.raises(BudgetExceeded):
        led.record(JobRecord("j2", "member_a", 7.0))


def test_reserve_warning_between_14_and_16():
    led = BudgetLedger()
    led.record(JobRecord("j1", "member_b", 12.0, status="completed"))
    d = led.check("member_b", 3.0)
    assert d.allowed and any("reserve" in w for w in d.warnings)


def test_split_jobs_sum_per_owner_and_owners_are_independent():
    led = BudgetLedger()
    for k in range(4):
        led.record(JobRecord(f"a{k}", "member_a", 4.0, status="completed"))
    assert led.consumed("member_a") == 16.0
    assert not led.check("member_a", 0.25).allowed
    assert led.check("member_b", 14.0).allowed


def test_no_implicit_reset_across_save_load(tmp_path):
    path = tmp_path / "ledger.jsonl"
    led = BudgetLedger()
    led.record(JobRecord("j1", "member_c", 10.0, status="completed",
                         start_utc="2026-01-01T00:00:00+00:00", end_utc="2026-01-01T10:00:00+00:00"))
    led.save(path)
    later = BudgetLedger.load(path)  # e.g. weeks later, a fresh process
    assert later.consumed("member_c") == 10.0
    assert not later.check("member_c", 7.0).allowed
    assert any("renewal status unknown" in w for w in later.check("member_c", 1.0).warnings)


def test_failed_jobs_count_cancelled_do_not():
    led = BudgetLedger()
    led.record(JobRecord("j1", "member_d", 5.0, status="failed"))
    led.record(JobRecord("j2", "member_d", 5.0, status="cancelled"))
    assert led.consumed("member_d") == 5.0


def test_renewal_requires_named_verifier(tmp_path):
    led = BudgetLedger()
    led.record(JobRecord("j1", "member_a", 15.0, status="completed"))
    with pytest.raises(ValueError):
        led.renew(Renewal("member_a", 32.0, verified_by="", evidence="ticket"))
    led.renew(Renewal("member_a", 32.0, verified_by="pi_name", evidence="ticket #123"))
    assert led.check("member_a", 7.0).allowed
    led.save(tmp_path / "l.jsonl")
    reloaded = BudgetLedger.load(tmp_path / "l.jsonl")
    assert reloaded.window("member_a").limit_hours == 32.0 and reloaded.renewals
