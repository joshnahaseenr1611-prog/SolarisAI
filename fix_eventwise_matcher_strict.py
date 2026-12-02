from pathlib import Path

script = Path("analyze_eventwise_alerts.py")
source = script.read_text(encoding="utf-8")

start = source.index("def match_episodes_to_flares(")
end = source.index("\ndef main():", start)

replacement = r'''
def match_episodes_to_flares(episodes, flares, horizon_minutes):
    """
    Strict onset-based matching:
    an alert episode must START within the forecast window before a flare.
    An episode that began earlier and merely remained active is not a
    new warning for that flare.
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

            # Episode onset must be within [flare - horizon, flare).
            if window_start <= episode_start < flare_time:
                lead_minutes = (
                    flare_time - episode_start
                ).total_seconds() / 60.0

                candidates.append((idx, lead_minutes))

        if candidates:
            # Match the latest eligible alert onset before the flare.
            best_idx, lead = max(
                candidates,
                key=lambda item: episodes[item[0]]["episode_start_utc"]
            )

            used_episode_indices.add(best_idx)

            episodes[best_idx]["matched_flare_id"] = str(flare["flare_id"])
            episodes[best_idx]["matched_flare_class"] = flare["flare_class"]
            episodes[best_idx]["matched_flare_start_utc"] = flare_time
            episodes[best_idx]["lead_time_minutes"] = lead
            episodes[best_idx]["is_matched"] = True
'''
script.write_text(source[:start] + replacement + source[end:], encoding="utf-8")
print("Replaced matcher with strict alert-onset matching.")
