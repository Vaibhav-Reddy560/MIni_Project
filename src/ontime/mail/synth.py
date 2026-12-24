"""A synthetic student inbox, shaped like a real Bengaluru engineering student's mail.

The mix follows the real inbox PathOS has seen: Google Classroom, NPTEL, IEEE notices, club and
college events, a placement portal, LinkedIn and job digests, promotions, bank alerts, ride and order
mail. Each message carries what the models learn from and are judged on:

* `kind` — event (something to attend at a time), task (something to do by a deadline), update
  (worth knowing, no action or time) or ignore (promotions, newsletters, social noise);
* `act` — whether this student would add it to their day, from a per-category habit;
* `spans` — exactly where each DATE, TIME, PLACE and COURSE appears, for detail extraction;
* `app_kind` — a noisy stand-in for the kind PathOS's on-device model would propose, with the
  confusions seen on real mail (promotions read as tasks and events).

It exists so the pipeline can be built and shown before enough real labelled mail exists. Results
on it are about the pipeline; the real test is the hand-labelled real mail.
"""
from __future__ import annotations

import random
import re
from dataclasses import dataclass
from datetime import date, datetime, timedelta

import pandas as pd

from .. import config

COURSES = ["Deep Learning", "Compiler Design", "Computer Networks", "Natural Language Processing", "Operating Systems",
           "Environmental Studies", "Machine Learning", "Cloud Computing", "Data Visualization", "Big Data Analytics",
           "Reinforcement Learning", "Cryptography and Network Security", "Software Engineering", "Computer Vision"]
ASSIGNMENTS = ["Lab report {n}", "Assignment {n}", "Quiz {n}", "Case study {n}", "Problem set {n}", "Lab record {n}",
               "Worksheet {n}", "Tutorial sheet {n}", "Coding exercise {n}", "Unit {n} test"]
CAMPUS_PLACES = ["Seminar Hall 1", "Main Auditorium", "PJA Block Room 304", "Library Conference Room", "CSE Seminar Hall",
                 "Lab 4, 3rd floor", "Room 112", "Open Air Theatre", "Placement Cell", "Mechanical Block Hall",
                 "Golden Jubilee Hall", "Room 206, Admin Block"]
CITY_PLACES = ["Koramangala", "Indiranagar", "Whitefield", "Bangalore International Exhibition Centre", "NIMHANS Convention Centre",
               "Taj MG Road", "Bagmane Tech Park", "IISc Bangalore", "Jayanagar 4th Block", "Electronic City", "HSR Layout",
               "Manyata Tech Park"]
CLUBS = ["ACM Student Chapter", "Rotaract Club", "Google Developer Student Club", "Coding Club", "AI & ML Society",
         "Entrepreneurship Cell", "NSS Unit", "Robotics Club", "Music Club", "Literary Club", "Photography Club"]
EVENTS = ["Tech Talk on Generative AI", "Workshop on MLOps", "Guest Lecture on Edge AI", "Ideathon 2026", "Hack-a-Thon 3.0",
          "Paper Presentation Contest", "Career Guidance Session", "Webinar on Quantum Computing", "Alumni Meet",
          "Kaggle Days Meetup", "Data Science Bootcamp", "Startup Pitch Night", "Cultural Fest", "Coding Contest",
          "Robotics Expo", "Open Source Sprint", "Design Thinking Workshop"]
COMPANIES = ["Infosys", "Bosch", "Goldman Sachs", "Accenture", "Walmart Labs", "Deloitte", "Samsung R&D", "Mercedes-Benz R&D",
             "Juspay", "Razorpay", "Flipkart", "Siemens", "Cisco", "Intuit", "Oracle"]
PEOPLE = ["Ananya Rao", "Rohit Sharma", "Kavya N", "Arjun Menon", "Sneha Patil", "Vikram Shetty", "Divya K", "Rahul Gowda",
          "Meghana S", "Priya Iyer", "Aditya Kulkarni", "Nikhil Jain"]
TEACHERS = ["Dr. Shobha G", "Prof. Ramesh K", "Dr. Lakshmi Narayan", "Prof. Anitha M", "Dr. Suresh Babu", "Prof. Deepa R"]
ANNOUNCEMENT_OPENERS = ["Dear all,", "Students are informed that", "Hello everyone,", "Attention all students:", "Dear class,"]
# No real mail is ever trained on. Common senders (the college, Google Classroom, LinkedIn, Uber,
# BookMyShow) appear here as in any student's inbox, so the real-mail test is also scored separately
# for senders this generator uses and for the rest (pipeline.by_sender).
BRANDS = [("Zomato", "noreply@zomato.com"), ("Myntra", "offers@myntra.com"), ("Flipkart", "offers@flipkart.com"),
          ("Ajio", "ajio@ajio.com"), ("Croma", "deals@croma.com"), ("Domino's", "offers@dominos.co.in"),
          ("Lenskart", "hello@lenskart.com"), ("BookMyShow", "offers@bookmyshow.com"), ("Udemy", "no-reply@udemy.com"),
          ("Zepto", "hi@zeptonow.com"), ("Spotify", "no-reply@spotify.com"), ("Ola", "offers@olacabs.com")]

# Slot → entity type, for spans.
ENTITY = {"date": "DATE", "deadline": "DATE", "time": "TIME", "time_range": "TIME", "place": "PLACE", "course": "COURSE"}


@dataclass
class Category:
    name: str
    kind: str
    act_p: float
    weight: float
    senders: list
    subjects: list
    bodies: list


def _c(name, kind, act_p, weight, senders, subjects, bodies) -> Category:
    return Category(name, kind, act_p, weight, senders, subjects, bodies)


# The last subject and the last body of every category are held out: test mail is written in words
# the models never trained on.
CATEGORIES = [
    _c("classroom_assignment", "task", 0.95, 7,
       [("{teacher} (Classroom)", "no-reply@classroom.google.com")],
       ["New assignment: \"{assignment}\"", "Due tomorrow: \"{assignment}\"", "Reminder: {assignment} is due {deadline}",
        "New quiz assignment: \"{assignment}\"", "Work due soon in {course}"],
       ["{teacher} posted a new assignment in {course}.\n{assignment}\nDue {deadline}, {time}\nOpen the assignment in Classroom.",
        "{teacher} posted a new quiz assignment in {course}.\n{assignment}\nDue: {deadline}\nPlease submit before the deadline.",
        "Your work for {assignment} in {course} is due {deadline} at {time}. Turn it in before then.",
        "Hand in {assignment} for {course} no later than {deadline}, {time}. Submissions after that are marked late."]),
    _c("classroom_announcement", "update", 0.25, 4,
       [("{teacher} (Classroom)", "no-reply@classroom.google.com")],
       ["New announcement: \"{opener}…\"", "New announcement in {course}", "New material: \"{course} slides, unit {n}\"",
        "Unit {n} notes uploaded for {course}"],
       ["{teacher} posted a new announcement in {course}: the slides for unit {n} have been uploaded. Go through them before the next class.",
        "{teacher} posted new material in {course}: Unit {n} notes and reference papers.",
        "{opener} the {course} class will continue as per the regular schedule. Bring your lab records.",
        "Reading for the coming week in {course} is now on the stream: chapter {n} of the textbook."]),
    _c("classroom_meeting", "task", 0.85, 2,
       [("{teacher} (Classroom)", "no-reply@classroom.google.com"), ("Project Coordinator", "project.coord@bmsce.ac.in")],
       ["Meet your project guide by {deadline}", "Submit your project title by {deadline}", "Project review schedule"],
       ["{opener} kindly meet your guide to finalise your project title by {deadline}. Bring a one-page abstract.",
        "All teams must submit the project title and abstract to the coordinator by {deadline}, {time}.",
        "Each team has to upload its review slides to the shared folder before {deadline}."]),
    _c("course_assignment", "task", 0.8, 3,
       [("NPTEL", "onlinecourses@nptel.iitm.ac.in"), ("Swayam", "noreply@swayam.gov.in"), ("Udemy for Business", "learn@udemy.com")],
       ["Week {n} assignment for {course} is open", "Reminder: Week {n} assignment closes {deadline}",
        "{course} - Assignment {n} submission deadline", "Last chance: {course} assignment {n}"],
       ["Dear Learner, Assignment-{n} for {course} is now open. Submit it on or before {deadline}, {time} IST.",
        "Assignment {n} of {course} closes on {deadline} at {time}. Late submissions will not be evaluated.",
        "Your graded quiz for week {n} of {course} must be completed by {deadline}."]),
    _c("college_event", "event", 0.6, 4,
       [("{club}", "{club_mail}@bmsce.ac.in"), ("Student Affairs", "studentaffairs@bmsce.ac.in")],
       ["{event} | {date}", "Invitation: {event} by {club}", "Join us for the {event} on {date}", "{club} presents {event}",
        "You're invited: {event}"],
       ["Greetings from {club}! We invite you to the {event} on {date} from {time_range} at {place}. Register at the link below.",
        "The {club} is organising a {event} on {date} at {time} in the {place}. All students are encouraged to attend.",
        "{event}\nDate: {date}\nTime: {time_range}\nVenue: {place}\nCertificates will be provided to all participants.",
        "Come along to {event}, {date}, {time}, {place}. Snacks provided!"]),
    _c("external_event", "event", 0.22, 6,
       [("IEEE Bangalore Section", "bangalore@ieee.org"), ("IEEE Student Activities", "students@ieee.org"),
        ("Devfolio", "hello@devfolio.co"), ("Analytics Vidhya", "events@analyticsvidhya.com")],
       ["Registrations open: {event}", "Save the date: {event}, {date}", "{event} — seats filling fast",
        "Invitation to {event} in {place}", "Final reminder for {event}"],
       ["Join {event} on {date} at {time} at {place}. Seats are limited — register now.",
        "We are pleased to invite you to {event}, to be held on {date} at {place}. Registration closes soon.",
        "Don't miss {event}! Happening {date}, {time_range}, {place}. Passes available online.",
        "{event} brings together students and industry on {date} at {place}, starting {time}."]),
    _c("hackathon", "event", 0.5, 2,
       [("Devfolio", "hello@devfolio.co"), ("{club}", "{club_mail}@bmsce.ac.in"), ("HackerEarth", "events@hackerearth.com")],
       ["{event}: 24-hour hackathon on {date}", "Registrations open for {event}", "Your team is shortlisted for {event}"],
       ["Your team has been shortlisted for {event}! Report at {place} on {date} by {time}. Carry your college ID.",
        "{event} — a 24-hour national-level hackathon on {date} at {place}. Register your team by {deadline}.",
        "Build something in 36 hours: {event} kicks off {date}, {time} at {place}."]),
    _c("placement_task", "task", 0.75, 3,
       [("Placement Cell", "placements@bmsce.ac.in"), ("Training and Placement Office", "tpo@bmsce.ac.in")],
       ["{company} internship drive - register now", "{company} hiring: register by {deadline}",
        "Last date to apply for {company} is {deadline}", "Action needed: {company} application"],
       ["{company} is hiring interns for 2027. Eligible students must register on the portal by {deadline}, {time}.",
        "Register for the {company} recruitment drive before {deadline}. Upload your updated resume to the portal.",
        "Students interested in {company} must fill in the application form before {deadline}."]),
    _c("placement_session", "event", 0.65, 2,
       [("Placement Cell", "placements@bmsce.ac.in"), ("Training and Placement Office", "tpo@bmsce.ac.in")],
       ["{company} pre-placement talk on {date}", "Online test for {company} scheduled on {date}", "{company} interview schedule"],
       ["The {company} pre-placement talk will be held on {date} at {time} in the {place}. Attendance is mandatory for registered students.",
        "Shortlisted students: the {company} online test is on {date} from {time_range}. Join 15 minutes early.",
        "Interviews with {company} take place on {date} in the {place}, starting {time}."]),
    _c("placement_result", "update", 0.3, 1,
       [("Placement Cell", "placements@bmsce.ac.in")],
       ["{company} results announced", "Shortlist for {company} interviews"],
       ["The list of students shortlisted for {company} has been published on the portal. Check your status.",
        "Congratulations to all students selected by {company}. Results are on the portal."]),
    _c("exam_notice", "update", 0.55, 2,
       [("Controller of Examinations", "coe@bmsce.ac.in"), ("Academic Section", "academics@bmsce.ac.in")],
       ["CIE {n} timetable published", "Revised SEE timetable", "Holiday on {date}", "Notice regarding internal assessment"],
       ["The CIE {n} timetable for 5th semester has been published. Exams begin on {date}. Check the notice board for room allotment.",
        "The college will remain closed on {date} on account of a public holiday. Classes will resume the next day.",
        "Please note the revised SEE timetable. {course} exam is now on {date} at {time}.",
        "Internal assessment marks for {course} will be displayed on {date}."]),
    _c("fee_due", "task", 0.85, 1,
       [("Accounts Section", "accounts@bmsce.ac.in")],
       ["Fee payment due by {deadline}", "Reminder: pay the examination fee", "Pending dues"],
       ["The examination fee for the 5th semester must be paid by {deadline}. Late payment attracts a fine of ₹{amount}.",
        "Students who have not paid the hostel fee must do so before {deadline}, {time}.",
        "Clear your pending library dues of ₹{amount} before {deadline} to get your hall ticket."]),
    _c("friend_plan", "event", 0.7, 2,
       [("{person}", "{person_mail}@gmail.com")],
       ["Plan for {weekday}?", "Movie on {date}?", "Group study {date}", "Meet up?"],
       ["Hey! Are you free on {date}? We're planning to meet at {place} around {time}. Let me know.",
        "Group study for {course} on {date} at {time} in the {place}. Bring your notes.",
        "Bro, we're all heading to {place} {date} at {time}. Coming?"]),
    _c("promo", "ignore", 0.02, 22,
       [("{brand}", "{brand_mail}")],
       ["{discount}% off — today only", "Flat {discount}% off on your next order", "Weekend sale: up to {discount}% off",
        "Big sale starts {date}!", "Your exclusive coupon inside 🎁", "We miss you! Here's {discount}% off", "Fresh drops for you ✨",
        "Hurry, your cart is waiting", "Members save more this week"],
       ["Get {discount}% off on your next order. Offer valid till {date}. T&C apply.", "Two great deals, live for 24 hours only.",
        "Refer a friend and you both get {discount}% off.", "Shop the new collection — free delivery on orders above ₹{amount}.",
        "Upgrade before {date} and save {discount}%.", "Grab it before it's gone: prices drop to ₹{amount}."]),
    _c("newsletter", "ignore", 0.02, 9,
       [("Medium Daily Digest", "noreply@medium.com"), ("Product Hunt Daily", "hello@producthunt.com"),
        ("Towards Data Science", "newsletter@towardsdatascience.com"), ("The Hindu", "newsletters@thehindu.co.in"),
        ("Kaggle", "no-reply@kaggle.com"), ("GitHub", "noreply@github.com")],
       ["Your daily digest", "Top stories for you today", "This week in machine learning", "5 tools you should try",
        "Trending in your network", "The weekly roundup"],
       ["Here are this week's top stories, picked for you.", "New posts from writers you follow.",
        "Catch up on what you missed this week.", "A free guide to get you started today.", "Read the full issue online."]),
    _c("social", "ignore", 0.03, 10,
       [("{person} via LinkedIn", "invitations@linkedin.com"), ("LinkedIn", "messages-noreply@linkedin.com"),
        ("Internshala", "noreply@internshala.com"), ("Instagram", "no-reply@mail.instagram.com"), ("Naukri", "info@naukri.com")],
       ["{person} sent you a connection request", "People you may know", "{person} commented on your post",
        "Jobs picked for you", "Internship openings at {company}", "You appeared in {n} searches this week"],
       ["{person} would like to join your professional network.", "Explore jobs that match your profile.",
        "See who viewed your profile this week.", "New roles you might like are waiting."]),
    _c("bank_alert", "update", 0.05, 3,
       [("SBI Alerts", "alerts@sbi.co.in"), ("HDFC Bank", "alerts@hdfcbank.net"), ("ICICI Bank", "credit_cards@icicibank.com")],
       ["Transaction alert: ₹{amount} debited", "Your a/c is debited for ₹{amount}", "UPI transaction successful"],
       ["₹{amount} has been debited from your account via UPI on {date}. If you did not initiate this, report it immediately.",
        "Your account was credited with ₹{amount} on {date}.", "A payment of ₹{amount} was made using your card."]),
    _c("security", "update", 0.15, 1,
       [("Microsoft account team", "account-security-noreply@accountprotection.microsoft.com"), ("GitHub", "noreply@github.com")],
       ["New sign-in to your account", "Your verification code is {otp}", "Unusual sign-in activity"],
       ["A new sign-in was detected on a Mac device. If this was you, you don't need to do anything.",
        "Use {otp} to verify your sign-in. It expires in 10 minutes.", "We blocked a sign-in attempt from an unknown device."]),
    _c("ride_receipt", "update", 0.05, 3,
       [("Uber Receipts", "noreply@uber.com"), ("Rapido", "receipts@rapido.bike"), ("Ola", "invoices@olacabs.com")],
       ["Your {weekday} trip receipt", "Your Rapido ride receipt", "Ride invoice for {date}"],
       ["Thanks for riding. Total ₹{amount}. Trip from {place} to {place2}.", "Your ride on {date} cost ₹{amount}.",
        "Invoice attached for your trip of ₹{amount}."]),
    _c("order_update", "update", 0.1, 2,
       [("Amazon.in", "shipment-tracking@amazon.in"), ("Flipkart", "noreply@flipkart.com")],
       ["Your order has shipped", "Out for delivery: your order", "Delivered: your package"],
       ["Your order of \"{item}\" has shipped and will arrive by {date}.", "Your package is out for delivery today.",
        "Your package was handed over at the door."]),
]

# Categories added after the failure analysis on hand-written validation mail: marketing that talks
# like an event, automated noise that reads like an update, deadlines that aren't assignments, and
# events that read like tasks. Hard negatives teach the boundary the first round got wrong.
EDTECH = [("Scaler Academy", "events@scaler.com"), ("upGrad", "noreply@upgrad.com"), ("Great Learning", "info@mygreatlearning.com"),
          ("Coding Ninjas", "hello@codingninjas.com"), ("Simplilearn", "webinars@simplilearn.com"), ("Physics Wallah", "skills@pw.live"),
          ("Masai School", "events@masaischool.com"), ("Newton School", "hello@newtonschool.co"), ("Edureka", "webinar@edureka.co")]
CATEGORIES += [
    _c("edtech_marketing", "ignore", 0.03, 8,
       [("{edtech}", "{edtech_mail}")],
       ["Live masterclass {date}: crack product-based companies", "Free webinar: careers in {course}", "Register now: {course} bootcamp starts {date}",
        "Only 50 seats left for tonight's session", "Join 10,000+ learners this weekend", "Last chance: scholarship test on {date}",
        "Your seat is reserved — join at {time}"],
       ["Join our free live masterclass at {time} with industry experts. Register now, limited seats!",
        "Enrol before {date} and get a scholarship of up to ₹{amount}. Certificates for all participants.",
        "A {n}-week bootcamp on {course} with placement assistance. Early-bird offer ends {date}.",
        "Hundreds of students have already registered for this weekend's session. Don't miss out!",
        "Book your free counselling call today. Offer valid till {date}."]),
    _c("contest_promo", "ignore", 0.05, 3,
       [("{edtech}", "{edtech_mail}"), ("CodeChef", "contests@codechef.com"), ("LeetCode", "no-reply@leetcode.com"), ("HackerRank", "contests@hackerrank.com")],
       ["Contest alert: weekly contest this {weekday}", "Weekly coding challenge is live", "Compete and win goodies this weekend",
        "Starters {n} begins {date}"],
       ["Compete with thousands of coders {date} at {time}. Win goodies and rating points!",
        "Solve {n} problems this week to keep your streak alive.", "Register for the contest and climb the leaderboard."]),
    _c("job_digest", "ignore", 0.03, 5,
       [("LinkedIn Job Alerts", "jobalerts-noreply@linkedin.com"), ("Naukri", "info@naukri.com"), ("Indeed", "alert@indeed.com"),
        ("Foundit", "jobs@foundit.in")],
       ["{n} new jobs match your profile", "{course} intern: {n}+ new jobs in Bengaluru", "{company} and others are hiring",
        "Jobs you may be interested in"],
       ["{company} and {n} more companies are hiring. Apply now.", "See all jobs matching your search for {course} intern.",
        "New roles posted in the last 24 hours."]),
    _c("transactional_noise", "ignore", 0.02, 6,
       [("Paytm", "no-reply@paytm.com"), ("PhonePe", "noreply@phonepe.com"), ("{bank}", "{bank_mail}"), ("GitHub", "noreply@github.com"),
        ("Google Play", "googleplay-noreply@google.com"), ("Swiggy One", "one@swiggy.in")],
       ["Cashback of ₹{amount} credited", "OTP for your transaction", "Your free trial is ending", "Your subscription has been renewed",
        "Rewards points expiring soon", "Thanks for your payment"],
       ["Your cashback has been credited to your wallet.", "Your OTP is {otp} for a transaction of Rs {amount}. Do not share it with anyone.",
        "Upgrade now to keep using premium features.", "Your plan renews automatically. No action needed.",
        "You have {n} reward points. Redeem them before they expire."]),
    _c("renewal_due", "task", 0.75, 3,
       [("Library", "library@bmsce.ac.in"), ("BMTC", "info@mybmtc.com"), ("Hostel Office", "hostel@bmsce.ac.in"),
        ("Accounts Section", "accounts@bmsce.ac.in")],
       ["Book overdue: please return it", "Your monthly pass expires in {n} days", "Renew your hostel room by {deadline}",
        "ID card renewal pending"],
       ["The book issued to you was due on {date}. Return it to avoid a fine of ₹{amount}.",
        "Renew your student bus pass before {deadline} to keep travelling.",
        "Submit the renewal form at the office before {deadline}.", "Collect your renewed ID card from the office by {deadline}."]),
    _c("disruption_notice", "update", 0.2, 3,
       [("Hostel Office", "hostel@bmsce.ac.in"), ("Estate Office", "estate@bmsce.ac.in"), ("{teacher} (Classroom)", "no-reply@classroom.google.com")],
       ["Water supply interruption on {weekday}", "Power shutdown {date}", "Tomorrow's {course} class is cancelled", "Wi-Fi maintenance tonight"],
       ["There will be no water supply on {date} from {time_range} due to maintenance.",
        "Power will be off in the academic blocks on {date} from {time_range}.",
        "Tomorrow's {course} class is cancelled. A make-up class will be announced later.",
        "Campus Wi-Fi will be down tonight for maintenance."]),
    _c("scheduled_session", "event", 0.7, 4,
       [("Project Coordinator", "project.coord@bmsce.ac.in"), ("{club}", "{club_mail}@bmsce.ac.in"), ("{teacher} (Classroom)", "no-reply@classroom.google.com"),
        ("Microsoft Teams", "noreply@email.teams.microsoft.com")],
       ["Mini project review {n} schedule", "Study Jam: hands-on with {course}", "You've been invited to: guest lecture on {course}",
        "Lab viva on {date}", "Doubt-clearing session {date}"],
       ["Review {n} for all teams will be held on {date} in the {place}. Bring your report.",
        "Bring your laptop! {date}, {time_range}, {place}.", "{date}, {time_range}. Join on Teams.",
        "The {course} lab viva is on {date} at {time} in the {place}."]),
    # Notifications from the tools a student uses: worth knowing, nothing to do, not noise.
    _c("tool_notification", "update", 0.05, 4,
       [("Microsoft account team", "account-security-noreply@accountprotection.microsoft.com"), ("Dropbox", "no-reply@dropbox.com"),
        ("Slack", "feedback@slack.com"), ("Bitbucket", "notifications-noreply@bitbucket.org"), ("Webex", "messenger@webex.com"),
        ("Overleaf", "notifications@overleaf.com"), ("Kaggle", "noreply@kaggle.com")],
       ["Unusual sign-in activity on your account", "Your meeting recording is ready", "{person} shared a file with you",
        "Build succeeded on main", "{person} commented on your project", "Your notebook finished running"],
       ["We noticed a new sign-in to your account from a new device. If this was you, there's nothing to do.",
        "The recording of the {course} discussion is now available to view.", "{person} shared 'Mini project report draft' with you.",
        "All checks passed on your latest commit.", "{person} left a comment on your {course} project.",
        "Your version {n} finished running; the output is ready to view."]),
]
BANKS = [("SBI Alerts", "alerts@sbi.co.in"), ("HDFC Bank", "alerts@hdfcbank.net"), ("ICICI Bank", "alerts@icicibank.com"),
         ("Axis Bank", "alerts@axisbank.com"), ("Kotak Bank", "alerts@kotak.com")]

NOISE = ["This is a system generated mail, please do not reply.", "Unsubscribe | Manage preferences", "Sent from my iPhone",
         "Regards,\nThe Team", "Thanks & regards", "Click here to view in browser.", "Please ignore if already done.",
         "For queries, contact the office.", ""]

ITEMS = ["boAt Rockerz 450", "Logitech mouse", "Casio fx-991EX", "Notebook pack", "USB-C hub", "Data structures textbook"]


def _date_phrase(rng: random.Random, received: date, target: date) -> str:
    delta = (target - received).days
    options = [target.strftime("%-d %b"), target.strftime("%-d %B %Y"), target.strftime("%B %-d, %Y"),
               target.strftime("%d/%m/%Y"), target.strftime("%A, %-d %B"), target.strftime("%-d") + _suffix(target.day) +
               target.strftime(" %B"), target.strftime("%b %-d")]
    if delta == 1:
        options += ["tomorrow"] * 3
    if delta == 0:
        options += ["today"] * 3
    if 2 <= delta <= 6:
        options += [f"this {target.strftime('%A')}"]
    return rng.choice(options)


def _suffix(day: int) -> str:
    return "th" if 11 <= day <= 13 else {1: "st", 2: "nd", 3: "rd"}.get(day % 10, "th")


def _time_phrase(rng: random.Random, hour: int, minute: int) -> str:
    t = datetime(2000, 1, 1, hour, minute)
    return rng.choice([t.strftime("%-I:%M %p"), t.strftime("%-I %p").lower() if minute == 0 else t.strftime("%-I:%M %p"),
                       t.strftime("%H:%M"), t.strftime("%-I.%M %p")])


def _fill(template: str, values: dict, entity_slots: dict) -> tuple[str, list]:
    """Fills {slots}; returns the text and the spans of entity slots."""
    out, spans, pos = [], [], 0
    for match in re.finditer(r"\{(\w+)\}", template):
        out.append(template[pos:match.start()])
        offset = sum(len(p) for p in out)
        value = str(values[match.group(1)])
        out.append(value)
        slot = match.group(1)
        if slot in entity_slots:
            spans.append((offset, offset + len(value), entity_slots[slot]))
        pos = match.end()
    out.append(template[pos:])
    return "".join(out), spans


def generate(n: int = 3000, start: date = date(2026, 8, 17), end: date = date(2026, 11, 21),
             seed: int = config.SEED) -> pd.DataFrame:
    rng = random.Random(seed)
    weights = [c.weight for c in CATEGORIES]
    rows = []
    span_days = (end - start).days
    for i in range(n):
        category = rng.choices(CATEGORIES, weights)[0]
        received = datetime.combine(start + timedelta(days=rng.randrange(span_days + 1)), datetime.min.time()) \
            + timedelta(hours=rng.randint(6, 23), minutes=rng.randint(0, 59))
        target_day = received.date() + timedelta(days=rng.choice([0, 1, 1, 2, 3, 4, 5, 6, 7, 9, 12, 14]))
        hour, minute = rng.choice([(9, 0), (10, 0), (10, 30), (11, 0), (14, 0), (15, 30), (16, 0), (17, 0), (18, 0), (23, 59), (9, 30)])
        end_hour = min(hour + rng.choice([1, 2, 3]), 23)
        club = rng.choice(CLUBS)
        person = rng.choice(PEOPLE)
        brand, brand_mail = rng.choice(BRANDS)
        values = {
            "course": rng.choice(COURSES), "assignment": rng.choice(ASSIGNMENTS).format(n=rng.randint(1, 9)),
            "teacher": rng.choice(TEACHERS), "n": rng.randint(1, 12),
            "date": _date_phrase(rng, received.date(), target_day), "deadline": _date_phrase(rng, received.date(), target_day),
            "time": _time_phrase(rng, hour, minute),
            "time_range": f"{_time_phrase(rng, hour, minute)} to {_time_phrase(rng, end_hour, 0)}",
            "place": rng.choice(CAMPUS_PLACES if category.name in ("college_event", "placement_session", "hackathon", "friend_plan")
                                and rng.random() < 0.7 else CITY_PLACES),
            "place2": rng.choice(CITY_PLACES), "event": rng.choice(EVENTS), "club": club,
            "club_mail": re.sub(r"[^a-z]", "", club.lower())[:12], "company": rng.choice(COMPANIES),
            "person": person, "person_mail": person.lower().replace(" ", ".").replace(".", "") + str(rng.randint(1, 99)),
            "brand": brand, "brand_mail": brand_mail, "discount": rng.choice([10, 15, 20, 25, 30, 40, 50, 70]),
            "amount": rng.choice([49, 99, 150, 299, 499, 1200, 2500, 7499]), "name": "Vaibhav", "otp": rng.randint(100000, 999999),
            "weekday": target_day.strftime("%A"), "item": rng.choice(ITEMS), "opener": rng.choice(ANNOUNCEMENT_OPENERS),
            "edtech": "", "edtech_mail": "", "bank": "", "bank_mail": "",
        }
        values["edtech"], values["edtech_mail"] = rng.choice(EDTECH)
        values["bank"], values["bank_mail"] = rng.choice(BANKS)
        sender_name_t, sender_addr_t = rng.choice(category.senders)
        sender_name, _ = _fill(sender_name_t, values, {})
        sender_addr, _ = _fill(sender_addr_t, values, {})
        subject_i, body_i = rng.randrange(len(category.subjects)), rng.randrange(len(category.bodies))
        subject_t, body_t = category.subjects[subject_i], category.bodies[body_i]
        held_out = subject_i == len(category.subjects) - 1 or body_i == len(category.bodies) - 1
        # Promotions' dates aren't the student's dates; keep their spans out of the labels.
        entity_slots = {} if category.kind == "ignore" else ENTITY
        subject, s_spans = _fill(subject_t, values, entity_slots)
        body, b_spans = _fill(body_t, values, entity_slots)
        greeting = rng.choice(["", "", "Hi Vaibhav,\n", "Dear Student,\n", "Hello,\n"])
        if greeting:
            b_spans = [(a + len(greeting), b + len(greeting), t) for a, b, t in b_spans]
            body = greeting + body
        footer = rng.choice(NOISE)
        if footer:
            body = body + "\n" + footer
        text = subject + "\n" + body
        spans = s_spans + [(a + len(subject) + 1, b + len(subject) + 1, t) for a, b, t in b_spans]
        act = int(rng.random() < category.act_p)
        app_kind = _app_kind(rng, category.kind)
        uses_date = any(slot in body_t + subject_t for slot in ("{date}", "{deadline}"))
        uses_time = any(slot in body_t + subject_t for slot in ("{time}", "{time_range}"))
        rows.append({
            "id": f"syn-{i:05d}", "received_at": pd.Timestamp(received, tz=config.TIMEZONE), "sender_name": sender_name,
            "sender_address": sender_addr, "subject": subject, "body": body, "text": text, "kind": category.kind,
            "category": category.name, "act": act, "app_kind": app_kind, "spans": spans, "held_out": held_out,
            "true_date": target_day if uses_date and category.kind != "ignore" else None,
            "true_time": f"{hour:02d}:{minute:02d}" if uses_time and category.kind != "ignore" else None,
        })
    return pd.DataFrame(rows).sort_values("received_at").reset_index(drop=True)


def _app_kind(rng: random.Random, kind: str) -> str:
    """What PathOS's on-device model would have proposed: it never says ignore, and reads many
    promotions as tasks or events (as it did on the real inbox)."""
    table = {
        "event": [("event", 0.8), ("task", 0.1), ("update", 0.1)],
        "task": [("task", 0.75), ("event", 0.1), ("update", 0.15)],
        "update": [("update", 0.6), ("task", 0.25), ("event", 0.15)],
        "ignore": [("task", 0.35), ("update", 0.35), ("event", 0.3)],
    }[kind]
    return rng.choices([k for k, _ in table], [p for _, p in table])[0]
