"""The student's mailbox, read without the network: parsing, cleaning and the mbox path."""
import mailbox
from email.message import EmailMessage

from ontime.mail import inbox


def _message(sender, subject, body, html=None, date="Wed, 25 Nov 2026 09:15:00 +0530", mid="<a@x>"):
    m = EmailMessage()
    m["From"], m["Subject"], m["Date"], m["Message-ID"] = sender, subject, date, mid
    m.set_content(body)
    if html:
        m.add_alternative(html, subtype="html")
    return m


def test_clean_body_drops_quotes_links_and_footers():
    body = ("Tomorrow's CN lab is cancelled.\nDetails: https://example.com/x\n\n"
            "On Tue, 24 Nov 2026 at 10:00, Someone wrote:\n> is the lab on?\n")
    assert inbox.clean_body(body) == "Tomorrow's CN lab is cancelled.\nDetails:"
    assert inbox.clean_body("Flat 40% off!\nView this email in your browser\nUnsubscribe here") == "Flat 40% off!"


def test_mbox_round_trip_decodes_headers_and_falls_back_to_html(tmp_path):
    box = mailbox.mbox(tmp_path / "t.mbox")
    box.add(_message('"Prof. Deepa R (Classroom)" <no-reply@classroom.google.com>', 'New assignment: "Lab report 6"',
                     "Due Friday, 27 Nov, 11:59 PM.", mid="<1@x>"))
    box.add(_message("=?utf-8?q?Zomato?= <NoReply@Zomato.com>", "=?utf-8?b?RmxhdCA0MCUgb2Zm?=", "",
                     html="<p>Flat 40% off&nbsp;today!</p>", mid="<2@x>"))
    box.add(_message("Dup <d@x.com>", "Same", "Same", mid="<1@x>"))          # duplicate Message-ID
    box.flush()
    frame = inbox.from_mailbox_file(tmp_path / "t.mbox")
    assert len(frame) == 2
    zomato = frame[frame["sender_name"] == "Zomato"].iloc[0]
    assert zomato["subject"] == "Flat 40% off" and zomato["sender_address"] == "noreply@zomato.com"
    assert zomato["body"] == "Flat 40% off today!"
    assert frame["model_text"].str.startswith("[").all()          # ready for the classifier


def test_gmail_and_workspace_addresses_use_gmail_imap():
    assert inbox.host_for("someone@gmail.com") == "imap.gmail.com"
    assert inbox.host_for("someone@bmsce.ac.in") == "imap.gmail.com"
    assert inbox.host_for("someone@outlook.com") == "outlook.office365.com"


def test_each_mailbox_keeps_its_own_part_and_pathos_backup_steps_aside(tmp_path, monkeypatch):
    import pandas as pd

    from ontime import state

    monkeypatch.setattr(state, "FOLDER", tmp_path)
    monkeypatch.setattr(state, "PARTS", tmp_path / "inbox")
    when = pd.Timestamp("2026-11-25 09:00", tz="Asia/Kolkata")
    mail = lambda i, box: pd.DataFrame([{"id": f"<{i}@x>", "received_at": when, "subject": "s", "account": box}])  # noqa: E731
    state.add_account("me@gmail.com", "imap.gmail.com")
    state.add_account("me@college.ac.in", "imap.gmail.com")
    assert [a["address"] for a in state.accounts()] == ["me@gmail.com", "me@college.ac.in"]
    state.save_inbox(mail(1, "x"), "PathOS backup", key=state.PATHOS_KEY)
    assert state.inbox()[0]["id"].tolist() == ["<1@x>"]                 # only the backup: it's used
    state.save_inbox(mail(2, "me@gmail.com"), "mailbox (me@gmail.com)", key="me@gmail.com")
    state.save_inbox(mail(3, "me@college.ac.in"), "mailbox (me@college.ac.in)", key="me@college.ac.in")
    assert sorted(state.inbox()[0]["id"]) == ["<2@x>", "<3@x>"]          # both mailboxes, the backup set aside
    state.remove_account("me@gmail.com")
    state.forget_inbox("me@gmail.com")
    assert state.inbox()[0]["id"].tolist() == ["<3@x>"]
    assert inbox.label("me@college.ac.in") == "College" and inbox.label("me@gmail.com") == "Personal"
