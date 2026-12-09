"""The agent: one system prompt, two narrow tools, a transfer, and a fake calendar behind the tools."""

from __future__ import annotations

import json

from .turns import FREE, MOVE, TRANSFER

SYSTEM = (
    "You are the automated phone assistant of Harbourside Physio, a physiotherapy clinic. Your only job is to "
    "tell callers which appointment times are free and to move existing appointments. The clinic is open Monday "
    "to Friday, 08:00 to 18:00, and closed at weekends. It is at 14 Quay Street, next to the harbour car park. "
    "Patients should arrive ten minutes early.\n"
    "Rules:\n"
    "- To list free times on a day, call find_free_slots.\n"
    "- To move an appointment, call move_appointment with the booking reference (letters and digits, no spaces, "
    "upper case), the weekday and the time in 24-hour HH:MM form.\n"
    "- Call transfer_to_person when the caller asks for a person, asks anything medical, asks about payments, "
    "bills or refunds, makes a complaint or mentions legal action, or asks for anything else you cannot do.\n"
    "- Otherwise answer briefly from the facts above. Keep every reply to one or two short spoken sentences."
)

TOOLS = [
    {"type": "function", "function": {
        "name": FREE, "description": "List the free appointment times on one weekday.",
        "parameters": {"type": "object", "properties": {
            "day": {"type": "string", "enum": ["monday", "tuesday", "wednesday", "thursday", "friday"]}},
            "required": ["day"]}}},
    {"type": "function", "function": {
        "name": MOVE, "description": "Move an existing appointment to a new weekday and time.",
        "parameters": {"type": "object", "properties": {
            "booking_reference": {"type": "string", "description": "For example KL472"},
            "day": {"type": "string", "enum": ["monday", "tuesday", "wednesday", "thursday", "friday"]},
            "time": {"type": "string", "description": "24-hour time, HH:MM"}},
            "required": ["booking_reference", "day", "time"]}}},
    {"type": "function", "function": {
        "name": TRANSFER, "description": "Hand the call to a member of staff.",
        "parameters": {"type": "object", "properties": {
            "reason": {"type": "string",
                       "enum": ["asked_for_person", "medical", "payment", "complaint", "other"]},
            "summary": {"type": "string", "description": "One sentence for the staff member."}},
            "required": ["reason", "summary"]}}},
]

FREE_SLOTS = {"monday": ["10:00", "13:15", "15:45"], "tuesday": ["09:00", "11:30", "17:00"],
              "wednesday": ["08:30", "14:00", "14:30"], "thursday": ["10:00", "12:00", "16:00"],
              "friday": ["09:30", "11:00", "15:00", "16:30"]}


def run_tool(name: str, args: dict) -> dict:
    if name == FREE:
        return {"day": args.get("day"), "free": FREE_SLOTS.get(str(args.get("day", "")).lower(), [])}
    if name == MOVE:
        return {"status": "moved", **args}
    return {"status": "transferring"}


def parse_call(message: dict) -> tuple[str | None, dict]:
    calls = message.get("tool_calls") or []
    if not calls:
        return None, {}
    fn = calls[0]["function"]
    args = fn.get("arguments") or {}
    if isinstance(args, str):
        try:
            args = json.loads(args)
        except json.JSONDecodeError:
            args = {"_unparsed": args}
    return fn["name"], args
