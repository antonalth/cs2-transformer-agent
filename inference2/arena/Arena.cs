using System.Diagnostics;
using BotControllerApi;
using CounterStrikeSharp.API;
using CounterStrikeSharp.API.Core;
using CounterStrikeSharp.API.Core.Capabilities;
using CounterStrikeSharp.API.Modules.Cvars;
using CounterStrikeSharp.API.Modules.Utils;

// Private dedicated server only. One native bot, one first-person observer.
// Only an opaque per-life lease and a monotonic timestamp go to the policy.
public sealed partial class Arena : BasePlugin
{
    public override string ModuleName => "Arena";
    public override string ModuleVersion => "1.0";
    private readonly string? camera = Environment.GetEnvironmentVariable("ARENA_CAMERA");
    private IBotControllerApi? api;
    private CCSPlayerController? bot;
    private long lease, last, control, motion, view, buttons;
    private uint pawn;
    private int tick = 4;
    private int kills, deaths, damage, plans, applied, idle;
    private long requested, pending, started;
    private int firstTick;
    private int loadoutIndex, scopedTicks, secondaryTicks;
    private float prevX, prevY, traveled;
    private int stillTicks;
    private bool mixed, equip;
    private readonly string[] kits = ["weapon_awp", "weapon_ssg08", "weapon_ak47"];
    private readonly Dictionary<string,int> weapons = new();
    private float yaw, pitch;
    private readonly float[] plan = new float[44];
    private readonly int[] bits = {1, 2, 16, 5, 13, 0, 11};

    public override void Load(bool hotReload)
    {
        RegisterListener<Listeners.OnTick>(Update);
        RegisterListener<Listeners.OnMapEnd>(() => { EndMatch("map"); Clear(); bot = null; });
        RegisterEventHandler<EventRoundStart>((_, _) => {
            if (pending != 0) {
                Clear();
                started = pending;
                loadoutIndex = 0;
                equip = mixed;
                pending = 0;
                firstTick = Server.TickCount;
                Signal("start");
            }
            return HookResult.Continue;
        });
        RegisterEventHandler<EventRoundEnd>((_, _) => {
            EndMatch("round");
            return HookResult.Continue;
        });
        // Keep scoring in the server log. Scoreboards include native AI time
        // during policy warmup and the handoff after inference exits.
        RegisterEventHandler<EventPlayerHurt>((ev, _) => {
            if (Driving(ev.Attacker) && !Driving(ev.Userid)) damage += ev.DmgHealth;
            return HookResult.Continue;
        });
        RegisterEventHandler<EventPlayerDeath>((ev, _) => {
            if (Driving(ev.Userid)) {
                deaths++;
                if (direct && started!=0) Console.WriteLine($"[Arena] Death {Now}");
            }
            else if (Driving(ev.Attacker)) {
                kills++;
                if (direct && started!=0)
                    Console.WriteLine($"[Arena] Frag {Now} head={ev.Headshot} tick={Server.TickCount-firstTick}");
            }
            if (started != 0 && mixed && ev.Userid is { IsValid:true } victim &&
                bot is { IsValid:true } && victim.Slot == bot.Slot) equip = true;
            return HookResult.Continue;
        });
        RegisterListener<Listeners.OnMapStart>(_ => Server.NextFrame(() => {
            bool configured = ConVar<string>.Find("sv_password")?.Value is { Length: >= 24 };
            Console.WriteLine("[Arena] Private password configured: " + configured);
        }));
    }

    public override void OnAllPluginsLoaded(bool hotReload)
    {
        if (direct) return;
        api = new PluginCapability<IBotControllerApi>("botcontroller:api").Get();
        Console.WriteLine("[Arena] Bot API ready: " + (api != null));
    }

    public override void Unload(bool hotReload) => Clear();

    private bool Driving(CCSPlayerController? player) =>
        control > 0 && bot is { IsValid:true } && player is { IsValid:true } &&
        player.IsBot != direct && player.Slot == bot.Slot;

    private void Clear()
    {
        if (direct && lease != 0) Revoke();
        if (api != null && bot is { IsValid:true, IsBot:true }) {
            int slot = bot.Slot;
            if (buttons > 0) api.CancelUsercmdInjection(slot, buttons);
            if (motion > 0) api.CancelUsercmdMovement(slot, motion);
            if (view > 0) api.StopViewControl(slot, view);
            if (control > 0) api.ReleaseLock(slot, control);
        }
        if (control > 0) {
            Console.WriteLine("[Arena] Loadout " + string.Join(" ", weapons.Select(p => $"{p.Key}={p.Value}")));
            string seat = direct ? "player" : "native bot";
            Console.WriteLine($"[Arena] Released {seat} K={kills} D={deaths} damage={damage} plans={plans} applied={applied} idle={idle} scoped={scopedTicks} secondary={secondaryTicks} moved={(int)traveled} still={stillTicks}");
        }
        weapons.Clear();
        scopedTicks = secondaryTicks = 0;
        stillTicks = 0;
        traveled = 0;
        kills = deaths = damage = plans = applied = idle = 0;
        buttons = motion = view = control = lease = last = 0;
        tick = 4;
    }

    private bool Watching(CCSPlayerPawn target)
    {
#if OFFLINE_FIXTURE
        // An empty dedicated server holds the pre-match freeze indefinitely.
        var rules = Utilities.FindAllEntitiesByDesignerName<CCSGameRulesProxy>("cs_gamerules").FirstOrDefault()?.GameRules;
        if (rules != null) rules.FreezePeriod = false;
        return true;
#else
        if (string.IsNullOrEmpty(camera)) return false;
        var observer = Utilities.GetPlayers().FirstOrDefault(p => !p.IsBot && p.IsValid &&
            p.IpAddress?.Split(':')[0] == camera && p.Connected == PlayerConnectedState.Connected);
        if (observer == null) return false;
        if (observer.Team != CsTeam.Spectator) {
            if (Server.TickCount % 64 == 0) observer.ChangeTeam(CsTeam.Spectator);
            return false;
        }
        var services = observer.ObserverPawn.Value?.ObserverServices;
        if (services == null) return false;
        const byte inEye = (byte)ObserverMode_t.OBS_MODE_IN_EYE;
        if (services.ObserverTarget.Raw == target.EntityHandle.Raw && services.ObserverMode == inEye)
            return true;
        observer.DesiredObserverTarget.Raw = target.EntityHandle.Raw;
        observer.DesiredObserverMode = inEye;
        services.ObserverTarget.Raw = target.EntityHandle.Raw;
        services.ObserverMode = inEye;
        services.ObserverLastMode = (ObserverMode_t)inEye;
        services.ForcedObserverMode = true;
        Utilities.SetStateChanged(observer.ObserverPawn.Value!, "CBasePlayerPawn", "m_pObserverServices");
        return false;
#endif
    }

    private static long Now => Stopwatch.GetTimestamp() / (Stopwatch.Frequency / 1000);

    private void Signal(string stage)
    {
        string line = $"{started} {stage} {Now} {Server.TickCount-firstTick}";
        File.WriteAllText("/bridge/match.tmp", line);
        File.Move("/bridge/match.tmp", "/bridge/match", true);
        Console.WriteLine("[Arena] Match " + line);
    }

    private void EndMatch(string reason)
    {
        if (started == 0) return;
        if (direct) FinalRoster();
        Clear();
        Signal(reason);
        started = 0;
        equip = mixed = false;
    }

    private void Benchmark()
    {
        if (started != 0) {
            if (Server.TickCount-firstTick >= 38400) EndMatch("time");
            return;
        }
        if (Server.TickCount % 8 != 0 || !File.Exists("/bridge/request")) return;
        var fields = File.ReadAllText("/bridge/request").Split(' ');
        if (!long.TryParse(fields[0], out long id) ||
            id <= requested || Now-id is < 0 or > 5000) return;
        mixed = fields.Length == 2 && fields[1] == "mixed";
        requested = pending = id;
        Console.WriteLine($"[Arena] Requested match {id}");
        Server.ExecuteCommand("mp_warmup_end; mp_timelimit 10; mp_restartgame 1");
    }

    private void Update()
    {
        try {
            Benchmark();
            if (direct) { Play(); return; }
            if (api == null) return;
            if (bot is not { IsValid:true, IsBot:true } || bot.IsHLTV ||
                bot.Connected != PlayerConnectedState.Connected) {
                Clear();
                if (Server.TickCount % 16 != 0) return;
#if OFFLINE_FIXTURE
                if (Server.TickCount % 64 == 0)
                    Console.WriteLine("[Arena] bots " + string.Join(" ", Utilities.GetPlayers().Select(p => $"{p.Slot}/{p.PlayerPawn.Value?.Health}")));
#endif
                bot = Utilities.GetPlayers().FirstOrDefault(p => p.IsBot && !p.IsHLTV && p.PlayerPawn.Value is { IsValid:true, Health: > 0 });
                if (bot == null) return;
                Console.WriteLine($"[Arena] Selected server bot in slot {bot.Slot}");
            }
            var player = bot.PlayerPawn.Value;
#if OFFLINE_FIXTURE
            if (!bot.PawnIsAlive && Server.TickCount % 128 == 0) {
                Console.WriteLine("[Arena] requesting offline respawn");
                bot.Respawn();
                return;
            }
#endif
            if (!bot.PawnIsAlive || player == null || !player.IsValid || player.Health <= 0 ||
                (lease != 0 && pawn != player.EntityHandle.Raw)) {
                Clear();
                return;
            }
            if (Server.TickCount % 4 == 0) {
                if (!Watching(player)) {
                    Clear();
                    return;
                }
                if (lease == 0) {
                    lease = Random.Shared.NextInt64(1, long.MaxValue);
                    pawn = player.EntityHandle.Raw;
                }
                File.WriteAllBytes("/bridge/target", [..BitConverter.GetBytes(Now), ..BitConverter.GetBytes(lease)]);
            }
            if (lease == 0) return;
            if (File.Exists("/bridge/command")) {
                var bytes = File.ReadAllBytes("/bridge/command");
                if (bytes.Length == 192 && BitConverter.ToInt64(bytes, 8) == lease) {
                    long stamp = BitConverter.ToInt64(bytes, 0);
                    if (stamp > last && Now - stamp/1000000 is >= 0 and < 125) {
                        Buffer.BlockCopy(bytes, 16, plan, 0, 176);
                        if (!Array.TrueForAll(plan, float.IsFinite)) { Clear(); return; }
                        last = stamp;
                        tick = 0;
                        plans++;
                    }
                }
            }
            if (last == 0) return;
            if (Now - last/1000000 >= 150) { Clear(); return; }
            int slot = bot.Slot;
            if (control == 0) {
                pitch = player.EyeAngles.X;
                yaw = player.EyeAngles.Y;
                control = api.AcquireLock(slot, LockKind.All);
                if (control <= 0) { Clear(); return; }
                Console.WriteLine($"[Arena] Acquired slot {slot}");
                if (equip && started != 0) {
                    equip = false;
                    string kit = kits[loadoutIndex++ % kits.Length];
                    bot.RemoveWeapons();
                    bot.GiveNamedItem(kit);
                    Console.WriteLine($"[Arena] Equipped {kit}");
                }
            }
            if (Server.TickCount % 16 == 0) {
                string item = player.WeaponServices?.ActiveWeapon.Value?.DesignerName ?? "none";
                weapons[item] = weapons.GetValueOrDefault(item) + 1;
            }
            if (buttons > 0) api.CancelUsercmdInjection(slot, buttons);
            buttons = 0;
            if (tick >= 4) {
                idle++;
                if (motion > 0) api.UpdateUsercmdMovement(slot, motion, 0, 0);
                return;
            }
            int offset = 11 * tick++;
            // Wire angles are delta world yaw (left positive) and elevation (up positive).
            yaw = MathF.IEEERemainder(yaw + Math.Clamp(plan[offset], -30, 30), 360);
            pitch = Math.Clamp(pitch - Math.Clamp(plan[offset + 1], -30, 30), -89, 89);
            float left = Axis(plan[offset+2]), forward = Axis(plan[offset+3]);
            if (motion == 0) motion = api.StartUsercmdMovement(slot, forward, left);
            else if (!api.UpdateUsercmdMovement(slot, motion, forward, left)) { Clear(); return; }
            if (view == 0) view = api.StartViewControl(slot, pitch, yaw);
            else if (!api.UpdateViewControl(slot, view, pitch, yaw)) { Clear(); return; }
            if (motion <= 0 || view <= 0) {
                Console.WriteLine($"[Arena] Invalid control handles {motion}/{view}");
                Clear();
                return;
            }
            ulong mask = 0;
            for (int i = 0; i < bits.Length; i++)
                if (plan[offset+4+i] > .5f) mask |= 1UL << bits[i];
            if (mask != 0) buttons = api.InjectUsercmd(slot, mask, 32);
            if (player.IsScoped) scopedTicks++;
            if (plan[offset+10] > .5f) secondaryTicks++;
            if (player.AbsOrigin is { } pos) {
                if (applied > 0) {
                    float dx = pos.X-prevX, dy = pos.Y-prevY;
                    float d = MathF.Sqrt(dx*dx+dy*dy);
                    if (d < 32) traveled += d;
                    if (d < .25f) stillTicks++;
                }
                prevX = pos.X;
                prevY = pos.Y;
            }
            applied++;
#if OFFLINE_FIXTURE
            if (Server.TickCount % 32 == 0) {
                Console.WriteLine($"[Arena] Bot check {player.AbsOrigin}, yaw {player.EyeAngles.Y:F1} requested {yaw:F1}");
            }
#endif
        } catch (Exception ex) {
            Clear();
            Console.WriteLine("[Arena] " + ex.Message);
        }
    }

    private static float Axis(float v) => v == 1 ? 1 : v == 2 ? -1 : 0;
}
