using CounterStrikeSharp.API;
using CounterStrikeSharp.API.Core;
using CounterStrikeSharp.API.Modules.Utils;

public sealed partial class Arena
{
    // Private real client mode. No bot API or observer view is used on this path.
    private readonly bool direct = Environment.GetEnvironmentVariable("ARENA_PLAYER") == "1";
    private readonly string[] blocks = ["weapon_ak47","weapon_glock","weapon_awp","weapon_ssg08"];
    private int readyTick, block = -1, sampleCount, fullCount, sampleMatch, deadSince;
    private long ackCount;
    // Evaluation only. Keep the controlled player's trajectory on the server
    // until the match ends. The policy container cannot read this filesystem.
    private readonly System.Text.StringBuilder? trajectory =
        Environment.GetEnvironmentVariable("ARENA_MOTION")=="1" ? new(3000000) : null;
    private int segment;
    private readonly string? probe = Environment.GetEnvironmentVariable("ARENA_PROBE");
    private static void Put(string path, byte[] bytes)
    {
        File.WriteAllBytes(path+".tmp", bytes);
        File.Move(path+".tmp", path, true);
    }
    private void Revoke()
    {
        Put("/seat/active", new byte[16]);
        Put("/bridge/target", new byte[16]);
        ackCount = 0;
    }
    private void FinalRoster()
    {
        if (trajectory!=null) {
            File.WriteAllText("/tmp/arena-motion.csv", trajectory.ToString());
            trajectory.Clear();
        }
        var roster = Utilities.GetPlayers().Where(p => p.IsValid && !p.IsHLTV &&
            p.Team is CsTeam.Terrorist or CsTeam.CounterTerrorist).ToArray();
        int hits = bot?.ActionTrackingServices?.MatchStats.Kills ?? 0;
        var scores = roster.Select(p => p.ActionTrackingServices?.MatchStats.Kills ?? 0).ToArray();
        Console.WriteLine($"[Arena] Player summary roster={roster.Length} full={fullCount} samples={sampleCount} scoreboardKills={hits} place={1+scores.Count(k=>k>hits)} leader={scores.DefaultIfEmpty().Max()}");
    }

    private void Play()
    {
        if (string.IsNullOrEmpty(camera)) return;
        int now = Server.TickCount;
        if (now%16 == 0 || bot == null) {
            var clients = Utilities.GetPlayers().Where(p => p.IsValid && !p.IsHLTV &&
                p.Connected == PlayerConnectedState.Connected).ToList();
            var own = clients.FirstOrDefault(p => !p.IsBot && p.IpAddress?.Split(':')[0] == camera);
            if (own == null || clients.Count(p=>!p.IsBot)!=1) { Clear(); bot=null; return; }
            if (bot == null || !bot.IsValid || own.Slot!=bot.Slot) {
                Clear();
                Console.WriteLine($"[Arena] Real player slot {own.Slot}");
            }
            bot = own;
            if (bot.Team is not (CsTeam.Terrorist or CsTeam.CounterTerrorist)) {
                if (now%64==0) bot.ChangeTeam(CsTeam.Terrorist);
                Clear();
                return;
            }
            int opponents = clients.Count(p=>p.IsBot && p.Team is CsTeam.Terrorist or CsTeam.CounterTerrorist);
            if (now%64 == 0) {
                if (started != 0) {
                    if (sampleMatch!=firstTick) { sampleCount=fullCount=0; sampleMatch=firstTick; }
                    sampleCount++;
                    if (opponents==23) fullCount++;
                }
                if (now%640 == 0) Console.WriteLine($"[Arena] Player seat {bot.Slot} bots={opponents} alive={bot.PawnIsAlive}");
            }
            if (opponents!=23 && started==0) {
                // This CS2 build exhausts the expert profile pool at 22.
                if (now%128==0 && opponents==22)
                    Server.ExecuteCommand("bot_add_ct hard; bot_quota 24");
                Clear(); readyTick=now+16; return;
            }
        }
        if (bot is not { IsValid:true, IsBot:false, PawnIsAlive:true } ||
            bot.PlayerPawn.Value is not { IsValid:true, Health: > 0 } player) {
            Clear();
            readyTick = now+10;
            if (deadSince==0) deadSince=now;
            if (now-deadSince>=192 && bot is { IsValid:true, PawnIsAlive:false } &&
                bot.Team is CsTeam.Terrorist or CsTeam.CounterTerrorist) {
                bot.Respawn();
                deadSince=now;
            }
            return;
        }
        deadSince=0;
        if (lease!=0 && player.EntityHandle.Raw!=pawn) { Clear(); readyTick=now+10; }
        if (now<readyTick || pending!=0) return;
        if (lease==0 && started==0 && probe is "awp" or "ssg08") {
            bot.RemoveWeapons();
            bot.GiveNamedItem("weapon_"+probe);
        }
        int next = Math.Clamp((now-firstTick)/(150*64),0,3);
        if (mixed && started!=0 && (equip || next!=block)) {
            Clear();
            equip=false;
            block=next;
            bot.RemoveWeapons();
            bot.GiveNamedItem(blocks[block]);
            Console.WriteLine($"[Arena] Equipped {blocks[block]} tick={now-firstTick}");
            readyTick=now+10;
            return;
        }
        if (lease == 0) {
            lease=Random.Shared.NextInt64(1,long.MaxValue);
            pawn=player.EntityHandle.Raw;
        }
        byte[] active=[.. BitConverter.GetBytes(Now), .. BitConverter.GetBytes(lease)];
        Put("/seat/active",active);
        Put("/bridge/target",active);
        if (!File.Exists("/seat/ack")) return;
        byte[] ack=File.ReadAllBytes("/seat/ack");
        if (ack.Length!=32 || BitConverter.ToInt64(ack,8)!=lease ||
            Now-BitConverter.ToInt64(ack,0)/1000000 is < 0 or > 120) {
            if (control>0) Clear();
            return;
        }
        if (control == 0) {
            control=1;
            segment++;
            Console.WriteLine($"[Arena] Acquired slot {bot.Slot} physical client");
        }
        long submitted=BitConverter.ToInt64(ack,16), n=BitConverter.ToInt64(ack,24);
        if (submitted!=last) { plans++; last=submitted; }
        if (n==ackCount) idle++;
        ackCount=n;
        if (now%16==0) {
            string item=player.WeaponServices?.ActiveWeapon.Value?.DesignerName ?? "none";
            weapons[item]=weapons.GetValueOrDefault(item)+1;
        }
        if (player.IsScoped) scopedTicks++;
        if (((ulong)bot.Buttons & (1UL<<11))!=0) secondaryTicks++;
        if (player.AbsOrigin is {} pos) {
            if (started!=0 && trajectory!=null) {
                var eyes = player.EyeAngles;
                trajectory.AppendLine(FormattableString.Invariant(
                    $"{now-firstTick},{segment},{pos.X:F3},{pos.Y:F3},{pos.Z:F3},{eyes.Y:F4},{eyes.X:F4},{(ulong)bot.Buttons & 1561},{(player.IsScoped ? 1 : 0)}"));
            }
            if (applied>0) {
                float dx=pos.X-prevX, dy=pos.Y-prevY;
                float d=MathF.Sqrt(dx*dx+dy*dy);
                if (d<32) traveled+=d;
                if (d<.25f) stillTicks++;
            }
            prevX=pos.X; prevY=pos.Y;
        }
        if (started==0 && now%8==0)
            Console.WriteLine($"[Arena] Probe {now} yaw={player.EyeAngles.Y:F2} pitch={player.EyeAngles.X:F2} scoped={player.IsScoped}");
        applied++;
    }
}
