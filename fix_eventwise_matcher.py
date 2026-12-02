from pathlib import Path

script = Path("analyze_eventwise_alerts.py")
source = script.read_text(encoding="utf-8")

start = source.index("def match_episodes_to_flares(")
end = source.index("\ndef main():", start)

replacement = r'''
def match_episodes_to_flares(episodes, flares, horizon_minutes):
    """
    Match an alert episode if its active interval overlaps the forecast
    window before a catalogue flare.

    This fixes the earlier bug that checked only episode_start_utc.
    """
    if not episodes or flares.empty:
        return

    episodes.sort(key=lambda x: x["episode_start_utc"])
    flares = flares.sort_values("start_time_utc")

    used_episode_indices = set()
    horizon = pd.Timedelta(minutes=horizon_minutes)

    for _, flare in flares.iterrows():
        flare_time = flare["start_time_utc"]
        window_start = flare_time - horizon
        candidates = []

        for idx, episode in enumerate(episodes):
            if idx in used_episode_indices:
                continue

            episode_start = pd.Timestamp(episode["episode_start_utc"])
            episode_end = pd.Timestamp(episode["episode_end_utc"])

            # Episode must have started before the flare and overlap
            # at least part of the valid forecast window.
            if episode_start < flare_time and episode_end >= window_start:
                first_alert_in_window = max(episode_start, window_start)
                lead_minutes = (
                    flare_time - first_alert_in_window
                ).total_seconds() / 60.0

                if 0 <= lead_minutes <= horizon_minutes:
                    candidates.append((idx, lead_minutes))

        if candidates:
            # Prefer the latest episode start among eligible episodes.
            best_idx, lead = max(
                candidates,
                key=lambda item: episodes[item[0]]["episode_start_utc"]
            )

            used_episode_indices.add(best_idx)

            episodes[best_idx]["matched_flare_id"] = flare["flare_id"]
            episodes[best_idx]["matched_flare_class"] = flare["flare_class"]
            episodes[best_idx]["matched_flare_start_utc"] = flare_time
            episodes[best_idx]["lead_time_minutes"] = lead
            episodes[best_idx]["is_matched"] = True

'''
script.write_text(source[:start] + replacement + source[end:], encoding="utf-8")
print("Updated event-to-alert matching function.")
