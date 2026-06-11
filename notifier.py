"""
notifier.py — Sends real-time dwell-warning SMS via Twilio.
"""

from twilio.rest import Client
from twilio.base.exceptions import TwilioRestException
from datetime import datetime
from typing import Tuple
import traceback
from config import Config


class AlertNotifier:

    def __init__(
        self,
        account_sid: str = "",
        auth_token: str = "",
        from_number: str = "",
        gmail_address: str = "",
        gmail_app_password: str = "",
    ):
        # If credentials not passed in, load directly from config file
        # This ensures credentials are always available even if sidebar passes empty strings
        if not account_sid or not auth_token or not from_number:
            cfg = Config()
            self.account_sid = (account_sid or cfg.get("TWILIO_ACCOUNT_SID", "")).strip()
            self.auth_token  = (auth_token  or cfg.get("TWILIO_AUTH_TOKEN",  "")).strip()
            self.from_number = (from_number or cfg.get("TWILIO_FROM_NUMBER", "")).strip()
        else:
            self.account_sid = account_sid.strip()
            self.auth_token  = auth_token.strip()
            self.from_number = from_number.strip()

        print(f"[Notifier] Init — SID={self.account_sid[:8] if self.account_sid else 'EMPTY'}... "
              f"FROM={self.from_number or 'EMPTY'} "
              f"CONFIGURED={self._is_configured()}")

    def _is_configured(self) -> bool:
        return bool(self.account_sid and self.auth_token and self.from_number)

    def _get_client(self) -> Client:
        return Client(self.account_sid, self.auth_token)

    def test_connection(self) -> Tuple[bool, str]:
        if not self._is_configured():
            return False, (
                "Twilio credentials missing.\n"
                f"SID: {'✅' if self.account_sid else '❌ EMPTY'}\n"
                f"Token: {'✅' if self.auth_token else '❌ EMPTY'}\n"
                f"From: {'✅' if self.from_number else '❌ EMPTY'}"
            )
        try:
            client = self._get_client()
            account = client.api.accounts(self.account_sid).fetch()
            return True, f"✅ Twilio connected! Account: {account.friendly_name}"
        except TwilioRestException as e:
            return False, f"❌ Twilio error: {e.msg}"
        except Exception as e:
            return False, f"❌ Connection error: {e}"

    def send_warning_sms(
        self,
        to_number: str,
        person_name: str,
        elapsed_seconds: int,
        person_id=None,
        location: str = "Monitored Zone",
    ) -> bool:
        print(f"[Notifier] Attempting SMS → TO={to_number} | FROM={self.from_number} | "
              f"SID={self.account_sid[:8] if self.account_sid else 'EMPTY'}...")

        if not self._is_configured():
            print("[Notifier] ❌ FAILED: credentials not configured.")
            print(f"  account_sid = '{self.account_sid}'")
            print(f"  auth_token  = '{self.auth_token[:4] if self.auth_token else ''}'...")
            print(f"  from_number = '{self.from_number}'")
            return False

        mins = elapsed_seconds // 60
        secs = elapsed_seconds % 60
        ts   = datetime.now().strftime("%H:%M:%S")

        body = (
            f"DWELLGUARD ALERT\n"
            f"Person  : {person_name}\n"
            f"Location: {location}\n"
            f"Dwell   : {mins}m {secs}s ({elapsed_seconds}s)\n"
            f"Time    : {ts}\n"
            f"This is warning message do not sit more than 1 minute in a same place."
        )

        try:
            client = self._get_client()
            message = client.messages.create(
                body=body,
                from_=self.from_number,
                to=to_number,
            )
            print(f"[Notifier] ✅ SMS sent to {to_number} | SID: {message.sid}")
            return True
        except TwilioRestException as e:
            print(f"[Notifier] ❌ Twilio SMS failed: {e.msg} (code: {e.code})")
            return False
        except Exception:
            print(f"[Notifier] ❌ Unexpected error:")
            traceback.print_exc()
            return False

    # Legacy alias
    def send_warning_email(self, to_email, person_name, elapsed_seconds, person_id=None, location="Monitored Zone"):
        return self.send_warning_sms(
            to_number=to_email,
            person_name=person_name,
            elapsed_seconds=elapsed_seconds,
            person_id=person_id,
            location=location,
        )
