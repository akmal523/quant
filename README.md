# Quant-AI

A daily portfolio manager for one EUR-based investor on Trade Republic.

You enter what you own; the app reviews it against your targets and says in plain
language what to buy, sell, or leave alone. You place the orders in the broker app.

## Install

Requires Python 3.11 or newer.

    ./install.sh        # Windows: install.bat

## Start

    ./start.sh          # Windows: start.bat

## Update

    ./update.sh         # Windows: update.bat

`update` backs up your data first, pulls the new version, reinstalls and migrates
the database.

## How it works

1. **Update holdings**: type each position from the broker app (value, profit,
   average cost per share) and confirm. Saving is the only way data enters.
2. **Portfolio**: total value, the day's change, and the ONE list of what to do,
   grouped into *Today* and *This month*. Each item is one action with one reason.
   Set each holding's class and target under **Update holdings → Class and
   target**; a holding without a target gets no buy/sell advice.
3. **Full analysis**: per-holding drill-down, the research funnel (ideas), the
   market trend and the pipeline health. **Run analysis** fetches fresh prices,
   fundamentals and news headlines and rescores everything.
4. **History** and **Settings**: the trade ledger, the advice log, the Telegram
   bot, Refresh prices, Update software, Back up now.

Scores are simple and explained: price trend (momentum and the 200-day
average), five fundamentals for stocks, and the tone of recent news headlines
(FinBERT, optional `news` extra). A part without enough data is left out and the
confidence drops; it is never guessed.

An optional daily timer (`schedule`, see below; Linux with systemd) refreshes
prices and re-evaluates the list on trading days, and each morning sends one
Telegram digest: value, day change, the market trend, what to do, what it is
watching (score, loss-alert distance, best swap candidate per holding),
notable news and any problems. Mail is not supported.

## Telegram bot: update holdings and log actions from your phone

Set up Telegram first (Settings → Set up Telegram, or `notify-setup`). Then
start the bot on the computer that holds your data, either way:

- **Settings → Telegram bot → Run the bot in the background** (or
  `bot --install`): a systemd user service that starts with the computer and
  restarts itself after an error. **Stop the bot** (`bot --off`) removes it.
- `bot` in a terminal, for a try-out (Ctrl+C stops it).

`bot --status` says whether it runs; `bot --restart` restarts it; `upgrade`
restarts it for you, so after an update it runs the new code. Its log:
`journalctl --user -u quant-bot`.

Send `/commands` (or tap "/" in the chat for the menu). Only the chat id saved
in Settings is answered.

| Command | What it does |
|---------|--------------|
| `/portfolio` | holdings, value, profit, now vs target |
| `/set SYMBOL VALUE PROFIT [COST]` | the broker numbers for one holding (COST is needed for a new one) |
| `/buy SYMBOL EUR [PRICE]` | add a buy; the price per share defaults to the latest close |
| `/sell SYMBOL EUR\|all [PRICE]` | record a sell |
| `/confirm`, `/cancel` | save or drop the pending change |
| `/todo`, `/done N` | the ONE list, numbered; mark item N done |
| `/history` | the latest trades and done actions |
| `/class`, `/class SYMBOL core\|active\|spec [TARGET%]` | list classes and targets; set one (a new holding is Active with no target until set) |
| `/watch` | per holding: score, distance to the loss alert, best swap candidate and the score it needs |
| `/dates` | birthdays and holidays in the next 60 days, with budgets |
| `/gift` | the whole year of occasions and the monthly gift pot |
| `/gift add NAME DD.MM [BUDGET]` | add an occasion (`/gift add "Aunt Clara" 29.12 20`) |
| `/gift remove NAME`, `/gift pot EUR` | remove one; set the monthly gift pot |
| `/gift import [BUDGET]` | add every yearly all-day event from your calendar |
| `/calendar` | calendar status: connected, events found, which are matched |
| `/calendar LINK`, `/calendar off` | connect your calendar (the bot deletes your message so the link does not stay in the chat); disconnect |
| `/commands`, `/help` | the list with examples |

A change is shown as the same review as **Update holdings** and is written only
on `/confirm`, through **Confirm and save** (table, ledger, value chart, the ONE
list), into the data folder on this computer. `/done` is **Mark done**.
Decimals may use a comma (`12,5`).

**While the computer is off or asleep**, Telegram keeps your messages for up to
24 hours; when the bot starts again it answers them in order, and each such
answer says when you sent it. A pending change (sent `/buy`, not yet
`/confirm`) survives a restart. Messages older than 24 hours are dropped by
Telegram; for an always-on bot, run the app on a machine that stays on.

## Savings plan, birthdays and your calendar

**Savings plan.** Set the plan day in **Settings** and the monthly amount per
holding in the **Plan_EUR_month** column of **Update holdings**. The broker runs
the plan by itself, so it is never a to-do: the digest and `/todo` say the day
before (and on the day) "savings plan buys 200 EUR … automatically - nothing to
do". If no buy is recorded after the date, they tell you which `/buy` to send.

**Birthdays and gifts.** Keep a list of occasions (name, date, budget) and a
monthly gift pot; Easter is computed every year. The morning digest shows
"Coming up" a week ahead (`remind_days_before`), and `/dates` / `/gift` list
them. Edit the list in any of three ways:

- Telegram: `/gift add`, `/gift remove`, `/gift pot`, `/gift import`;
- **Settings → Birthdays & calendar**: an editable table and the gift pot;
- by hand: `occasions.yaml` in the data folder (see
  [`examples/occasions.example.yaml`](examples/occasions.example.yaml)).

**Connect your calendar (optional).** Any calendar that gives an iCal (`.ics`)
link works: Google, Outlook, Apple, Nextcloud. For Google Calendar:

1. Open Google Calendar in a browser → the gear icon → **Settings**.
2. Under *Settings for my calendars*, click your calendar.
3. In **Integrate calendar**, copy **Secret address in iCal format**.
4. Give it to Quant-AI in one of these ways:
   - Telegram: send `/calendar <link>`. The bot saves it and deletes your
     message.
   - **Settings → Birthdays & calendar**: paste it into the hidden field and
     click **Save link**.
   - Terminal: `quant calendar --set`. It asks for the link without echoing it.

The link is stored only in `.env.local` next to your data folder (mode 600),
as `QUANT_CALENDAR_ICS_URL`. It is never logged or shown. The calendar is read
at most once a day. An event whose title contains an occasion's `match` text
sets that occasion's date, and `/calendar` lists birthdays that are not in your
list yet. Treat the link like a password: anyone who has it can read your
calendar. If it leaks, reset it in the same Google settings page. Remove it with
`/calendar off`, **Remove link**, or `quant calendar --off`.

## Where your data lives

Your positions, settings, database and backups live in your per-user data folder
(shown in Settings; on Linux `~/.local/share/quant-ai`), never in the repository.
Set `QUANT_DATA_DIR` to use a different folder.

Back up with **Settings → Back up now**. See [docs/backup.md](docs/backup.md).

## Command line (optional)

The app needs no terminal. For scripting, the same commands are available as

    .venv/bin/python -m quant.cli <command>      # Windows: .venv\Scripts\python -m quant.cli <command>

(or plain `quant <command>` inside an activated environment). Commands: `dash`, `calendar` (status; `--set`, `--off`, `--import`),
`refresh`, `daily`, `upgrade`, `backup`, `doctor`; `schedule` installs the daily
timer (`schedule --off` removes it, `schedule --status` reports it).

## Documentation

- [`CONTEXT.md`](CONTEXT.md) — vocabulary, architecture and the binding rules
- [`CHANGELOG.md`](CHANGELOG.md) — version history
- [`docs/`](docs/) — backup, performance, the stub/fallback policy, API reference
