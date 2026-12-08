// "Alpha Vault.exe": the program you double-click. Source of the launcher; built by tools/build_launcher.py with
// the C# compiler that is part of Windows (.NET Framework 4), so it is written in C# 5 and uses nothing else.
//
// What it does, in the folder it sits in:
//   1. not installed yet (.venv missing)  -> asks, then runs "Install Alpha Vault.cmd" and goes on
//   2. starts the dashboard without a console window and opens it in the browser
//   3. stays as an icon in the notification area: Open dashboard / Check for updates / Stop and exit
//   4. a newer release on GitHub -> asks, then runs `vault update` and starts itself again
//
// It starts and stops the dashboard only. An agent you started from the dashboard keeps running when you exit,
// exactly as with "Start Alpha Vault.cmd". It sends nothing anywhere: the update check is the program's own
// `vault.update.check()` (one request to GitHub's releases of the repository named in app.json).
//
//   "Alpha Vault.exe" [--port 8780] [--no-browser] [--no-update-check]
//   "Alpha Vault.exe" --stop [--port 8780]     ask the running one of this folder to stop its dashboard and exit
//
// Without --port the port is the one named in app.json ("port"), else 8780.

using System;
using System.Diagnostics;
using System.Drawing;
using System.IO;
using System.Management;
using System.Net.Sockets;
using System.Reflection;
using System.Text;
using System.Text.RegularExpressions;
using System.Threading;
using System.Windows.Forms;

[assembly: AssemblyTitle("Alpha Vault")]
[assembly: AssemblyProduct("Alpha Vault")]
[assembly: AssemblyDescription("Starts the Alpha Vault dashboard")]
[assembly: AssemblyVersion("1.0.0.0")]

static class Launcher
{
    const string Name = "Alpha Vault";
    static string root, python;
    const int FallbackPort = 8780;
    static int port = 0;
    static bool browser = true, updateCheck = true, stop = false;
    static string passedArgs = "";
    static Process dash;
    static NotifyIcon tray;
    static System.Windows.Forms.Timer watch;
    static Mutex single;
    static EventWaitHandle stopAsked;
    static Control ui;                 // a window that is never shown: other threads reach the main one through it

    [STAThread]
    static int Main(string[] args)
    {
        root = AppDomain.CurrentDomain.BaseDirectory.TrimEnd('\\', '/');
        for (int i = 0; i < args.Length; i++)
        {
            if (args[i] == "--port" && i + 1 < args.Length) { int.TryParse(args[++i], out port); }
            else if (args[i] == "--no-browser") browser = false;
            else if (args[i] == "--no-update-check") updateCheck = false;
            else if (args[i] == "--stop") stop = true;
        }
        if (port < 1024 || port > 65535) port = PortOfThisFolder();
        passedArgs = "--port " + port + (browser ? "" : " --no-browser") + (updateCheck ? "" : " --no-update-check");
        Directory.SetCurrentDirectory(root);
        python = Path.Combine(root, ".venv", "Scripts", "python.exe");
        Application.EnableVisualStyles();

        string id = "AlphaVault-" + port + "-" + root.ToLowerInvariant().GetHashCode().ToString("x");
        bool first;
        single = new Mutex(true, id, out first);
        if (stop)
        {
            if (first) return 0;                       // nothing of this folder is running
            try { using (EventWaitHandle ask = EventWaitHandle.OpenExisting(id + "-stop")) { ask.Set(); } }
            catch (Exception exc) { Log("stop request: " + exc.Message); return 1; }
            return 0;
        }
        if (!first) { OpenBrowser(); return 0; }       // already started from this folder: just show it
        stopAsked = new EventWaitHandle(false, EventResetMode.AutoReset, id + "-stop");
        try
        {
            if (!File.Exists(Path.Combine(root, "src", "vault", "cli.py")))
                return Fail("This file belongs in the Alpha Vault folder (next to the folder \"src\"). Put it back there and start it again.");
            if (!File.Exists(python) && !Install()) return 1;
            if (!StartDashboard()) return 1;
            ShowTray();
            if (updateCheck) new Thread(BackgroundUpdateCheck) { IsBackground = true }.Start();
            new Thread(WaitForStop) { IsBackground = true }.Start();
            Application.Run();
            return 0;
        }
        catch (Exception exc)
        {
            Log("error: " + exc);
            return Fail("Alpha Vault could not start: " + exc.Message);
        }
        finally { GC.KeepAlive(single); }
    }

    // -- small helpers ---------------------------------------------------------------------------

    static void Log(string text)
    {
        try
        {
            string folder = Path.Combine(root, "logs");
            Directory.CreateDirectory(folder);
            File.AppendAllText(Path.Combine(folder, "launcher.log"),
                DateTime.Now.ToString("yyyy-MM-dd HH:mm:ss") + "  " + text + Environment.NewLine, Encoding.UTF8);
        }
        catch (Exception) { }
    }

    static int Fail(string text)
    {
        Log("stopped: " + text);
        MessageBox.Show(text, Name, MessageBoxButtons.OK, MessageBoxIcon.Warning);
        return 1;
    }

    static string Url() { return "http://127.0.0.1:" + port + "/"; }

    static void OpenBrowser()
    {
        try { Process.Start(new ProcessStartInfo(Url()) { UseShellExecute = true }); }
        catch (Exception exc) { Log("browser: " + exc.Message); }
    }

    static int PortOfThisFolder()
    {
        try
        {
            Match found = Regex.Match(File.ReadAllText(Path.Combine(root, "app.json")), "\"port\"\\s*:\\s*(\\d+)");
            int named;
            if (found.Success && int.TryParse(found.Groups[1].Value, out named) && named >= 1024 && named <= 65535)
                return named;
        }
        catch (Exception) { }
        return FallbackPort;
    }

    static bool PortOpen()
    {
        try
        {
            using (TcpClient client = new TcpClient())
            {
                IAsyncResult wait = client.BeginConnect("127.0.0.1", port, null, null);
                bool ok = wait.AsyncWaitHandle.WaitOne(400) && client.Connected;
                if (ok) client.EndConnect(wait);
                return ok;
            }
        }
        catch (Exception) { return false; }
    }

    static Process Run(string file, string arguments, bool visible)
    {
        ProcessStartInfo info = new ProcessStartInfo(file, arguments);
        info.WorkingDirectory = root;
        info.UseShellExecute = false;
        info.CreateNoWindow = !visible;
        return Process.Start(info);
    }

    // -- 1. install ------------------------------------------------------------------------------

    static bool Install()
    {
        string installer = Path.Combine(root, "Install Alpha Vault.cmd");
        if (!File.Exists(installer))
        {
            Fail("Alpha Vault is not installed in this folder, and \"Install Alpha Vault.cmd\" is missing. Unpack the release again.");
            return false;
        }
        DialogResult answer = MessageBox.Show(
            "Alpha Vault is not installed in this folder yet.\n\nInstall it now? It creates its own Python environment inside this " +
            "folder and downloads its packages (internet needed, a minute or two). Python 3.11 or newer must be on this computer.",
            Name, MessageBoxButtons.YesNo, MessageBoxIcon.Question);
        if (answer != DialogResult.Yes) return false;
        Log("installing");
        using (Process p = Run("cmd.exe", "/c \"\"" + installer + "\"\"", true)) { p.WaitForExit(); }
        if (File.Exists(python)) return true;
        Fail("The installation did not finish. Its window said why (most often: Python 3.11 or newer is not installed).");
        return false;
    }

    // -- 2. the dashboard ------------------------------------------------------------------------

    static bool StartDashboard()
    {
        if (PortOpen())
        {
            Log("port " + port + " already answers: using the dashboard that is running");
            if (browser) OpenBrowser();
            return true;
        }
        dash = Run(python, "-m vault.cli dashboard --no-open --port " + port, false);
        Log("dashboard started (process " + dash.Id + ", port " + port + ")");
        for (int i = 0; i < 150; i++)          // up to a minute: the first start builds the database
        {
            if (PortOpen()) { if (browser) OpenBrowser(); return true; }
            if (dash.HasExited) break;
            Thread.Sleep(400);
        }
        bool died = dash.HasExited;
        StopDashboard();
        Fail(died ? "The dashboard stopped right after it started. The newest file in the folder \"logs\" says why."
                  : "The dashboard did not answer within a minute. The newest file in the folder \"logs\" says why.");
        return false;
    }

    // python.exe of a virtual environment is a small starter: the real interpreter is its child. Both are ended,
    // and nothing below them, so an agent started from the dashboard keeps running.
    static void StopDashboard()
    {
        if (dash == null) return;
        try
        {
            if (!dash.HasExited)
            {
                using (ManagementObjectSearcher search = new ManagementObjectSearcher(
                    "SELECT ProcessId, Name FROM Win32_Process WHERE ParentProcessId = " + dash.Id))
                {
                    foreach (ManagementObject item in search.Get())
                    {
                        string name = Convert.ToString(item["Name"]).ToLowerInvariant();
                        if (name != "python.exe" && name != "pythonw.exe") continue;
                        try { Process.GetProcessById(Convert.ToInt32(item["ProcessId"])).Kill(); } catch (Exception) { }
                    }
                }
                try { dash.Kill(); } catch (Exception) { }
            }
        }
        catch (Exception exc) { Log("stop: " + exc.Message); try { dash.Kill(); } catch (Exception) { } }
        Log("dashboard stopped");
        dash = null;
    }

    // -- 3. the icon in the notification area ----------------------------------------------------

    static void ShowTray()
    {
        ui = new Control();
        IntPtr made = ui.Handle;       // asking for the handle creates the window, on this (the main) thread
        GC.KeepAlive(made);
        tray = new NotifyIcon();
        string icon = Path.Combine(root, "assets", "alpha-vault.ico");
        try { tray.Icon = File.Exists(icon) ? new Icon(icon) : SystemIcons.Application; }
        catch (Exception) { tray.Icon = SystemIcons.Application; }
        tray.Text = Name + " (" + Url() + ")";
        ContextMenuStrip menu = new ContextMenuStrip();
        menu.Items.Add("Open dashboard", null, delegate { OpenBrowser(); });
        menu.Items.Add("Check for updates...", null, delegate { CheckNow(); });
        menu.Items.Add(new ToolStripSeparator());
        menu.Items.Add("Stop the dashboard and exit", null, delegate { Exit(); });
        tray.ContextMenuStrip = menu;
        tray.DoubleClick += delegate { OpenBrowser(); };
        tray.Visible = true;
        tray.ShowBalloonTip(4000, Name, "Running. Its icon is here in the notification area: right-click it to stop.", ToolTipIcon.Info);
        watch = new System.Windows.Forms.Timer();
        watch.Interval = 3000;
        watch.Tick += delegate
        {
            if (dash != null && dash.HasExited && !PortOpen())
            {
                Log("the dashboard process ended by itself");
                dash = null;
                Exit();
            }
        };
        watch.Start();
    }

    // "Alpha Vault.exe" --stop from another window (or from a script): the same as the menu's last line.
    static void WaitForStop()
    {
        stopAsked.WaitOne();
        Log("asked to stop");
        try { ui.BeginInvoke(new MethodInvoker(delegate { Exit(); })); }
        catch (Exception) { StopDashboard(); Environment.Exit(0); }
    }

    static void Exit()
    {
        if (watch != null) watch.Stop();
        StopDashboard();
        if (tray != null) { tray.Visible = false; tray.Dispose(); tray = null; }
        Application.Exit();
    }

    // -- 4. updates ------------------------------------------------------------------------------

    // The program's own check: "AVAILABLE=<version>", or "NONE=<why>".
    static string AskForUpdate()
    {
        try
        {
            ProcessStartInfo info = new ProcessStartInfo(python,
                "-c \"from vault import update; i = update.check(); " +
                "print(('AVAILABLE=' + str(i['latest'])) if i['available'] else ('NONE=' + str(i['note'] or 'this is the latest release')))\"");
            info.WorkingDirectory = root;
            info.UseShellExecute = false;
            info.CreateNoWindow = true;
            info.RedirectStandardOutput = true;
            using (Process p = Process.Start(info))
            {
                string text = p.StandardOutput.ReadToEnd();
                if (!p.WaitForExit(30000)) { try { p.Kill(); } catch (Exception) { } return "NONE=the check took too long"; }
                foreach (string line in text.Split('\n'))
                {
                    string clean = line.Trim();
                    if (clean.StartsWith("AVAILABLE=") || clean.StartsWith("NONE=")) return clean;
                }
            }
        }
        catch (Exception exc) { Log("update check: " + exc.Message); }
        return "NONE=the check could not run";
    }

    static void BackgroundUpdateCheck()
    {
        Thread.Sleep(8000);
        string answer = AskForUpdate();
        Log("update check: " + answer);
        if (!answer.StartsWith("AVAILABLE=") || tray == null) return;
        string version = answer.Substring("AVAILABLE=".Length);
        try { ui.BeginInvoke(new MethodInvoker(delegate { Offer(version); })); }
        catch (Exception exc) { Log("update offer: " + exc.Message); }
    }

    static void CheckNow()
    {
        string answer = AskForUpdate();
        Log("update check: " + answer);
        if (answer.StartsWith("AVAILABLE=")) Offer(answer.Substring("AVAILABLE=".Length));
        else MessageBox.Show("No update: " + answer.Substring("NONE=".Length) + ".", Name, MessageBoxButtons.OK, MessageBoxIcon.Information);
    }

    static void Offer(string version)
    {
        DialogResult answer = MessageBox.Show(
            "Version " + version + " of Alpha Vault is available.\n\nInstall it now? The dashboard closes, the update runs in a window, " +
            "and Alpha Vault starts again. Your data, logs, keys and settings are kept.\n\n" +
            "If the agent is running, stop it first (Stop, top right of the dashboard): it would go on with the old program files.",
            Name, MessageBoxButtons.YesNo, MessageBoxIcon.Question);
        if (answer != DialogResult.Yes) return;
        // This program cannot be replaced while it runs: a small script waits for it to end, updates, starts it again.
        string script = Path.Combine(root, "logs", "update-and-restart.cmd");
        string self = Assembly.GetExecutingAssembly().Location;
        Directory.CreateDirectory(Path.GetDirectoryName(script));
        File.WriteAllText(script,
            "@echo off\r\ntitle Alpha Vault - update\r\ncd /d \"" + root + "\"\r\n" +
            "ping -n 4 127.0.0.1 >nul\r\n" +
            "\"" + python + "\" -m vault.cli update\r\n" +
            "echo.\r\necho   Alpha Vault starts again when you press a key.\r\npause >nul\r\n" +
            "start \"\" \"" + self + "\" " + passedArgs + "\r\n", Encoding.Default);
        Log("updating to " + version);
        Run("cmd.exe", "/c \"\"" + script + "\"\"", true);
        Exit();
    }
}
