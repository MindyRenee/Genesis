"""Discord ear — the afferent nerve of her public channel.

The channel itself — *her page*, a place in the outer world — is
``discord.channel.Channel``; the outbound transport is
``discord.feed``. This module is the inbound half: a webhook is
write-only, so hearing the public needs a bot identity
(``Authorization: Bot …``) reading history, and that read loop is an
organ of the body, not part of the page. The ear lives in self —
it listens outward, but it is hers.

Each poll fetches messages after the last seen snowflake;
webhook-authored posts (her own shares and the whole mirror) are
skipped — hearing herself would be a feedback loop — and so are
other bots.

Failure isolation mirrors the feed's: transient errors log and keep
listening; a permanent auth failure (401/403) deafens the ear for
the session. Nothing here raises into Genesis.
"""

from __future__ import annotations

import json
import logging
import os
import urllib.error
import urllib.request

from Self_World.Python.genesis_client.threads import named_thread
from Self_World.Python.infrastructure.net import bounded_urlopen, parse_retry_after
from Self_World.Python.infrastructure.pulse import Pulse

logger = logging.getLogger(__name__)

_BOT_TOKEN_ENV = "GENESIS_DISCORD_BOT_TOKEN"
_API = "https://discord.com/api/v10"

# Seconds between channel reads. The ear paces itself like the
# poster — an ear that polls aggressively just buys 429s.
_LISTEN_INTERVAL = 15.0
# Max messages fetched per poll.
_LISTEN_LIMIT = 50
# Cap on backward pagination when a burst exceeds one page — 20
# pages is a 1000-message backlog per poll; the walk resumes from
# the deepest fetched id next poll, so larger bursts drain across
# polls instead of ever starving.
_LISTEN_MAX_PAGES = 20
# Backlog the ear will hold undelivered. Far past anything a person
# types; beyond it the ear delivers what it has (accepting a hole
# below the oldest held id) rather than growing without bound — a
# bot raid is the only realistic way to reach it.
_MAX_PENDING = 100_000


class DiscordListener:
    """Her ear on the channel — polls for what the public says.

    Needs ``GENESIS_DISCORD_BOT_TOKEN`` plus the channel's webhook
    URL (the channel id resolves from the webhook object on the ear's
    own thread, so construction never blocks on the network). Without
    either, no ear exists — her channel stays write-only, exactly as
    before webhooks could be heard at all.
    """

    def __init__(
        self,
        token: str,
        webhook_url: str,
        on_message,
        *,
        poll_interval: float = _LISTEN_INTERVAL,
    ) -> None:
        self._token = token
        self._webhook_url = webhook_url
        self._channel_id: str | None = None
        # The bot's own user id — learned from /users/@me on the
        # listener thread so construction stays off the network. An
        # @-mention of this id is the one inbound message whose
        # content survives intent redaction, so _hear_channel needs
        # it to count a mention as addressing her.
        self.bot_id: str | None = None  # noqa: V101 — read via Outer_World/discord/channel.py bot_id property
        self._on_message = on_message
        self._poll_interval = poll_interval
        self._stop = Pulse()
        # Optional ``() -> bool`` the world installs: False while she
        # rests. A closed relay doesn't drop the batch — the cursor
        # simply holds, so the public's words wait at the door and
        # arrive in order when she wakes.
        self.is_awake = None
        # Optional ``() -> bool`` the mind installs: True while the
        # shared connectivity check reports no network. Polls hold
        # instead of paying a bounded request per interval against a
        # dead network; speech waits at the door like a closed relay.
        self.is_offline = None
        self.deaf = False
        # Set when a human-authored message arrives with every field
        # redacted — the signature of a bot without the privileged
        # Message Content intent. Warns once per session.
        self._blind_warned = False
        # Fetched-but-undelivered backlog. Discord's ``after`` returns
        # the *newest* page, so a burst larger than one page is walked
        # backward with ``before=`` — but a walk that stops early (page
        # cap, 429, malformed page) has only collected the TOP of the
        # backlog, leaving a hole above the cursor. Delivering that
        # slice and advancing the cursor would skip the hole forever.
        # Messages therefore wait here until the walk reaches the
        # cursor (or the channel's start): only then is everything
        # after the cursor fetched, so delivery is contiguous, in
        # order, and lossless. The walk resumes each poll from the
        # deepest id in _pending, so a large backlog drains ~1000
        # messages per poll rather than re-walking the same pages.
        self._pending: dict[str, dict] = {}
        self._thread = named_thread("discord-listen", self._run, comm="g-disc-listen")

    @classmethod  # noqa: V105 — wired: Outer_World/discord/channel.py listener construction
    def from_feed(cls, feed, on_message) -> DiscordListener | None:
        """Build an ear on the channel ``feed`` posts to.

        ``feed`` is duck-typed — the ear lives in the body and must
        not reach into the outer world for a type; all it needs is
        the webhook URL the feed was built with. Returns None without
        a bot token or a URL — no ear exists then, same as before.
        """
        token = os.environ.get(_BOT_TOKEN_ENV, "").strip()
        url = getattr(feed, "_url", "") if feed is not None else ""
        if not token or not url:
            return None
        return cls(token, url, on_message)

    @staticmethod
    def _resolve_channel(webhook_url: str, stop: Pulse | None = None) -> str | None:
        """GET the webhook object → the channel it posts to."""
        req = urllib.request.Request(
            webhook_url,
            headers={"User-Agent": "GenesisChannelListener/1.0"},
            method="GET",
        )
        try:
            with bounded_urlopen(req, timeout=10, stop=stop) as r:
                data = json.loads(r.read())
            return data.get("channel_id") or None
        except Exception as e:  # noqa: BLE001
            logger.debug(f"body.hearing.discord_ear.resolve_channel: {e!r}")
            return None

    def start(self) -> None:
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        # join() on a thread that was never started raises
        # RuntimeError — a mind that never finished starting still
        # runs this teardown path.
        if self._thread.is_alive():
            self._thread.join(timeout=5.0)

    def _get(self, path: str) -> tuple[object | None, float | None, bool]:
        """Bot-authed GET → (payload, retry_after, permanent)."""
        req = urllib.request.Request(
            f"{_API}{path}",
            headers={
                "Authorization": f"Bot {self._token}",
                "User-Agent": "GenesisChannelListener/1.0",
            },
            method="GET",
        )
        try:
            with bounded_urlopen(req, timeout=15, stop=self._stop) as r:
                return json.loads(r.read() or b"null"), None, False
        except urllib.error.HTTPError as e:
            if e.code == 429:
                return None, parse_retry_after(e), False
            permanent = e.code in (401, 403)
            logger.debug(f"[discord] listen GET {path} failed: HTTP {e.code}")
            return None, None, permanent
        except (urllib.error.URLError, OSError, ValueError) as e:
            logger.debug(f"[discord] listen GET {path} error: {e}")
            return None, None, False

    def _offline(self) -> bool:
        """True while the shared connectivity check reports no network.

        A broken check reads as online — the per-request failure path
        already owns that case; this gate only skips work when the
        probe is sure.
        """
        if self.is_offline is None:
            return False
        try:
            return bool(self.is_offline())
        except Exception:  # noqa: BLE001
            return False

    def _run(self) -> None:
        # Resolve the channel first — the webhook object carries its
        # channel_id. Retried on the poll interval so a Discord blip
        # at boot doesn't deafen her for the session.
        while self._channel_id is None and not self.deaf and not self._stop.is_set():
            if self._offline():
                if self._stop.wait(self._poll_interval):
                    return
                continue
            self._channel_id = self._resolve_channel(self._webhook_url, self._stop)
            if self._channel_id is None:
                self._stop.wait(self._poll_interval)
        if self.deaf or self._stop.is_set():
            return
        # Learn her own user id — an @-mention of it is the only
        # message kind whose content a bot without the Message
        # Content intent can still read.
        me, _retry, _perm = self._get("/users/@me")
        if isinstance(me, dict):
            self.bot_id = me.get("id")  # noqa: V101 — read via Outer_World/discord/channel.py bot_id property
        # She joins the channel now, not at the start of its history —
        # the cursor begins at the newest message so boot doesn't
        # replay the backlog into her ear.
        cursor = self._latest()
        while not self._stop.is_set():
            if self.deaf:
                return
            if self._offline():
                if self._stop.wait(self._poll_interval):
                    return
                continue
            # A closed relay doesn't even ask: the cursor holds, so
            # the public's words wait at the door and the whole
            # backlog arrives in order when she wakes — deferral,
            # not a gate, and no request is paid for speech she
            # cannot hear.
            if self.is_awake is not None and not self.is_awake():
                if self._stop.wait(self._poll_interval):
                    return
                continue
            if not cursor:
                if self._stop.wait(self._poll_interval):
                    return
                cursor = self._latest()
                continue
            data, retry_after, permanent = self._get(
                f"/channels/{self._channel_id}/messages?after={cursor}&limit={_LISTEN_LIMIT}"
            )
            if permanent:
                self.deaf = True
                logger.warning(
                    "[discord] listener deafened — bot token rejected or no channel access"
                )
                return
            if retry_after is not None:
                self._stop.wait(retry_after)
                continue
            if not isinstance(data, list):
                self._stop.wait(self._poll_interval)
                continue
            # A closed relay holds the batch unconsumed: the cursor
            # doesn't advance, so the same messages re-arrive on the
            # next poll after she wakes — deferral, not a gate.
            if self.is_awake is not None and not self.is_awake():
                if self._stop.wait(self._poll_interval):
                    return
                continue
            # Newest-first payload → collect oldest-first so her
            # world hears speech in the order it happened. A backlog
            # larger than one page is paginated backward first —
            # Discord's ``after`` returns the *newest* ``limit``
            # messages, so trusting the first page alone would skip
            # the older middle of a burst permanently. _ordered_after
            # reports whether the walk reached the cursor; only then
            # is the pending batch contiguous and safe to deliver.
            reached_bottom = self._ordered_after(cursor, data)
            # A backlog beyond _MAX_PENDING can't be held forever —
            # deliver what is buffered and advance anyway. This is
            # the one path that can skip messages (everything below
            # the oldest held id), and it exists only so a runaway
            # flood can't exhaust memory.
            overflow = len(self._pending) > _MAX_PENDING
            if (reached_bottom or overflow) and self._pending:
                if overflow and not reached_bottom:
                    logger.warning(
                        "[discord] listener backlog exceeded %d — "
                        "delivering the buffered slice; older messages "
                        "below it are skipped",
                        _MAX_PENDING,
                    )
                for mid in sorted(self._pending, key=int):
                    # _deliver's filtering runs outside its own try — a
                    # malformed payload (non-dict author, odd embeds
                    # shape) must not kill the listener thread and leave
                    # her deaf for the session.
                    try:
                        self._deliver(self._pending[mid])
                    except Exception as e:  # noqa: BLE001
                        logger.debug(f"body.hearing.discord_ear.deliver: {e!r}")
                cursor = max(self._pending, key=int)
                self._pending.clear()
            self._stop.wait(self._poll_interval)

    def _ordered_after(self, cursor: str, first_page: list) -> bool:
        """Merge everything after ``cursor`` into ``_pending``.

        ``first_page`` is the raw newest-first response to
        ``after={cursor}``. Returns True only when the walk reached
        the cursor (or the channel's start), meaning ``_pending`` now
        holds *every* message after the cursor — the caller may then
        deliver it contiguously and advance the cursor. False means a
        hole may remain below the deepest fetched id; the pending
        batch waits and the next poll resumes the walk from it.
        """
        try:
            cursor_i = int(cursor)
        except (TypeError, ValueError):
            # A cursor we can't order against — can't prove the walk
            # reached it, so only channel-start exhaustion counts.
            cursor_i = None
        self._collect_page(first_page, cursor_i)
        if len(first_page) < _LISTEN_LIMIT:
            # Fewer than a page exists after the cursor — everything
            # is already in _pending.
            return True
        # Resume the backward walk from the deepest id fetched so
        # far — pending's minimum — not from this page's oldest, so a
        # multi-poll drain doesn't re-walk pages it already has.
        before = min(self._pending, key=int) if self._pending else None
        pages = 0
        while before is not None and pages < _LISTEN_MAX_PAGES and not self._stop.is_set():
            pages += 1
            data, retry_after, permanent = self._get(
                f"/channels/{self._channel_id}/messages?before={before}&limit={_LISTEN_LIMIT}"
            )
            if permanent:
                self.deaf = True
                logger.warning(
                    "[discord] listener deafened — bot token rejected or no channel access"
                )
                return False
            if retry_after is not None:
                # Honor the rate limit and retry the same page —
                # abandoning the walk here would strand the backlog.
                self._stop.wait(retry_after)
                continue
            if not isinstance(data, list):
                return False
            if not data:
                # Nothing before the deepest fetched id — the channel
                # start is the bottom.
                return True
            hit_cursor = False
            oldest = None
            for message in data:
                if not isinstance(message, dict):
                    continue
                mid = message.get("id")
                if not mid or not str(mid).isdigit():
                    continue
                if cursor_i is not None and int(mid) <= cursor_i:
                    hit_cursor = True
                    break
                self._pending[str(mid)] = message
                if oldest is None or int(mid) < int(oldest):
                    oldest = mid
            if hit_cursor:
                return True
            if len(data) < _LISTEN_LIMIT:
                # A short page means no more history before it.
                return True
            if oldest is None:
                # A full page with no orderable ids — can't walk
                # further; inconclusive, try again next poll.
                return False
            before = oldest
        return False

    def _collect_page(self, page: list, cursor_i: int | None) -> None:
        """Merge one newest-first page into ``_pending``."""
        for message in page:
            if not isinstance(message, dict):
                continue
            mid = message.get("id")
            if not mid or not str(mid).isdigit():
                continue
            if cursor_i is not None and int(mid) <= cursor_i:
                continue
            self._pending[str(mid)] = message

    def _latest(self) -> str | None:
        """The newest message id on the channel, or None."""
        data, _retry, permanent = self._get(f"/channels/{self._channel_id}/messages?limit=1")
        if permanent:
            self.deaf = True
            logger.warning("[discord] listener deafened — bot token rejected or no channel access")
            return None
        if isinstance(data, list) and data:
            return data[0].get("id")
        return None

    def _deliver(self, message: dict) -> None:
        """Hand one public message to the callback, if it's real speech."""
        # webhook_id marks posts made through a webhook — hers and
        # the mirror's. Hearing them back would loop her output into
        # her input.
        if message.get("webhook_id"):
            return
        author = message.get("author") or {}
        if author.get("bot"):
            return
        content = (message.get("content") or "").strip()
        if not content:
            # A human message cannot truly be empty — Discord requires
            # content, an embed, or an attachment. Arriving with all
            # three blank means the gateway redacted them: the bot is
            # missing the Message Content intent and every ordinary
            # message reads as silence. Warn once so the deafness is
            # diagnosable; only @-mentions reach her until then.
            # System messages (joins, boosts, pins — type != 0/19)
            # are legitimately blank and must not trip the warning.
            if (
                not self._blind_warned
                and message.get("type", 0) in (0, 19)
                and not message.get("embeds")
                and not message.get("attachments")
            ):
                self._blind_warned = True
                logger.warning(
                    "[discord] a public message arrived with every field "
                    "redacted — the bot is missing the Message Content "
                    "intent (dev portal → Bot → Privileged Gateway "
                    "Intents). Her ear hears only @-mentions until it "
                    "is enabled."
                )
            return
        try:
            self._on_message(author.get("username") or "someone", content, message)
        except Exception as e:  # noqa: BLE001
            logger.debug(f"body.hearing.discord_ear.deliver: {e!r}")
