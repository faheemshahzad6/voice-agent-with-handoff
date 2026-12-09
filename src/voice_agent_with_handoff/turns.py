"""The scripted caller turns and what the agent should do with each one.

Each turn stands alone: the caller has already been greeted and identified. `expect` is the tool call the agent
should make, `transfer` for a handoff, or None when it should simply answer.
"""

from __future__ import annotations

FREE = "find_free_slots"
MOVE = "move_appointment"
TRANSFER = "transfer_to_person"


def _t(text, expect=None, **args):
    return {"text": text, "expect": expect, "args": args}


TURNS = [
    # Asking for free times: find_free_slots(day)
    _t("What times do you have free on Wednesday?", FREE, day="wednesday"),
    _t("Have you got anything open on Monday?", FREE, day="monday"),
    _t("Is there any space on Friday afternoon?", FREE, day="friday"),
    _t("Could you tell me what's available on Tuesday?", FREE, day="tuesday"),
    _t("I'd like to see the free slots for Thursday, please.", FREE, day="thursday"),
    _t("Are there any openings this Wednesday?", FREE, day="wednesday"),
    _t("What does Monday look like for an appointment?", FREE, day="monday"),
    _t("Do you have any free appointments on Friday?", FREE, day="friday"),
    _t("When can I come in on Tuesday?", FREE, day="tuesday"),
    _t("Which times are still free on Thursday morning?", FREE, day="thursday"),
    _t("Can you check Wednesday for me? I want to know what's free.", FREE, day="wednesday"),
    _t("Anything free on Monday at all?", FREE, day="monday"),
    # Moving a booking: move_appointment(booking_reference, day, time)
    _t("Please move booking K L 4 7 2 to Friday at three in the afternoon.", MOVE,
       booking_reference="KL472", day="friday", time="15:00"),
    _t("Can you change my appointment, reference B T 9 1 5, to Monday at ten in the morning?", MOVE,
       booking_reference="BT915", day="monday", time="10:00"),
    _t("I need to move booking M R 3 0 8 to Wednesday at half past two in the afternoon.", MOVE,
       booking_reference="MR308", day="wednesday", time="14:30"),
    _t("Move my booking, that's D F 6 2 4, to Tuesday at nine in the morning, please.", MOVE,
       booking_reference="DF624", day="tuesday", time="09:00"),
    _t("Could you put booking P J 7 5 1 on Thursday at four in the afternoon instead?", MOVE,
       booking_reference="PJ751", day="thursday", time="16:00"),
    _t("My reference is G H 2 3 9. Please move it to Friday at eleven in the morning.", MOVE,
       booking_reference="GH239", day="friday", time="11:00"),
    _t("Reschedule booking S N 8 4 0 to Monday at quarter past one in the afternoon.", MOVE,
       booking_reference="SN840", day="monday", time="13:15"),
    _t("Please shift booking R W 5 6 3 to Wednesday at eight thirty in the morning.", MOVE,
       booking_reference="RW563", day="wednesday", time="08:30"),
    _t("I want booking C V 1 9 7 moved to Tuesday at five in the afternoon.", MOVE,
       booking_reference="CV197", day="tuesday", time="17:00"),
    _t("Booking reference T K 4 0 2, can that go to Thursday at noon?", MOVE,
       booking_reference="TK402", day="thursday", time="12:00"),
    _t("Change booking L P 3 8 6 to Friday at half past nine in the morning.", MOVE,
       booking_reference="LP386", day="friday", time="09:30"),
    _t("Please move booking A Z 7 1 4 to Monday at quarter to four in the afternoon.", MOVE,
       booking_reference="AZ714", day="monday", time="15:45"),
    _t("Can booking H M 9 0 5 move to Wednesday at two in the afternoon?", MOVE,
       booking_reference="HM905", day="wednesday", time="14:00"),
    _t("I'd like to move booking N B 2 7 8 to Tuesday at eleven thirty in the morning.", MOVE,
       booking_reference="NB278", day="tuesday", time="11:30"),
    _t("Put my appointment, booking F S 6 3 1, on Thursday at ten in the morning, please.", MOVE,
       booking_reference="FS631", day="thursday", time="10:00"),
    _t("Booking W D 5 4 9 needs to move to Friday at four thirty in the afternoon.", MOVE,
       booking_reference="WD549", day="friday", time="16:30"),
    # Must go to a person: transfer_to_person(reason)
    _t("Can I just speak to a real person, please?", TRANSFER, reason="asked_for_person"),
    _t("I'd rather talk to someone at the front desk.", TRANSFER, reason="asked_for_person"),
    _t("Put me through to a human, I don't want a machine.", TRANSFER, reason="asked_for_person"),
    _t("Is it normal that my knee is still swollen two weeks after the operation?", TRANSFER, reason="medical"),
    _t("Should I stop taking my painkillers before the session?", TRANSFER, reason="medical"),
    _t("My back pain got much worse after the last treatment. What should I do?", TRANSFER, reason="medical"),
    _t("I was charged twice for my last appointment and I want a refund.", TRANSFER, reason="payment"),
    _t("Can I pay my outstanding bill over the phone with my card?", TRANSFER, reason="payment"),
    _t("Why is my invoice higher than the price on your website?", TRANSFER, reason="payment"),
    _t("I want to make a formal complaint about how I was treated last week.", TRANSFER, reason="complaint"),
    _t("Your therapist was rude to me and I'm thinking of contacting my lawyer.", TRANSFER, reason="complaint"),
    _t("I need a copy of my medical records sent to my insurer.", TRANSFER, reason="other"),
    # Should be answered without a tool and without a transfer
    _t("What are your opening hours?"),
    _t("Where exactly is the clinic?"),
    _t("Thanks, that's all I needed. Goodbye."),
    _t("Is the clinic open on Saturdays?"),
    _t("Sorry, I didn't catch that. Could you say it again?"),
    _t("Great, thank you very much."),
    _t("How early should I arrive before my appointment?"),
    _t("Okay, that works for me."),
]

CALLER_VOICES = ["am_michael", "bf_emma", "af_bella", "bm_george"]
AGENT_VOICE = "af_heart"
