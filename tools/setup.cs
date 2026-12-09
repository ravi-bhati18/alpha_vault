// "AlphaVault-windows-x64-setup.exe": installs Alpha Vault for the user who runs it. No administrator rights.
//
// Built by tools/build_app.py with the C# compiler that is part of Windows (.NET Framework 4, C# 5). The packed app
// (the folder PyInstaller made, with its own Python inside) travels in this file as the resource "payload.zip".
//
//   setup.exe                 ask, install, start Alpha Vault
//   setup.exe /update         started by the app for an update: no questions, replace the program, start it again
//   setup.exe /silent         no questions and no messages (also /nostart: do not start the app afterwards)
//   setup.exe /uninstall      remove the program (this is what "Uninstall Alpha Vault.exe" in the program folder does)
//   setup.exe /dir=<folder>   install there instead; with /portable nothing is written outside that folder
//
// Where things go:
//   the program    %LOCALAPPDATA%\Programs\Alpha Vault        replaced by every install and update
//   my data        %LOCALAPPDATA%\Alpha Vault                 database, logs, keys, settings: never touched here
//                                                             (uninstall asks before it removes them)
// It adds a Start menu and a desktop shortcut and an entry under "Installed apps", all for this user only.

using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.Drawing;
using System.IO;
using System.IO.Compression;
using System.Reflection;
using System.Threading;
using System.Windows.Forms;
using Microsoft.Win32;

[assembly: AssemblyTitle("Alpha Vault Setup")]
[assembly: AssemblyProduct("Alpha Vault")]
[assembly: AssemblyDescription("Installs Alpha Vault for this user")]
[assembly: AssemblyVersion("1.0.0.0")]

static class Setup
{
    const string Name = "Alpha Vault";
    const string Window = "Alpha Vault.exe";
    const string Uninstaller = "Uninstall Alpha Vault.exe";
    const string UninstallKey = @"Software\Microsoft\Windows\CurrentVersion\Uninstall\AlphaVault";
    static bool silent, update, portable, start = true;
    static string dir, version = "";

    [STAThread]
    static int Main(string[] args)
    {
        bool uninstall = false, named = false;
        string local = Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData);
        dir = Path.Combine(local, "Programs", Name);
        foreach (string arg in args)
        {
            string a = arg.ToLowerInvariant();
            if (a == "/silent") silent = true;
            else if (a == "/update") update = true;
            else if (a == "/uninstall") uninstall = true;
            else if (a == "/portable") portable = true;
            else if (a == "/nostart") start = false;
            else if (a.StartsWith("/dir=")) { dir = Path.GetFullPath(arg.Substring(5).Trim('"')); named = true; }
        }
        // Windows does not rename a folder that a running program has as its working folder. The app starts this
        // setup for an update and its own working folder was the program folder, so setup inherited it and was
        // itself what kept "the program folder in use". Setup works from the temp folder, wherever it was started.
        try { Directory.SetCurrentDirectory(Path.GetTempPath()); } catch (Exception) { }
        // "Uninstall Alpha Vault.exe" removes the program it sits next to, wherever that was installed.
        string here = Path.GetDirectoryName(Assembly.GetExecutingAssembly().Location);
        if (uninstall && !named && File.Exists(Path.Combine(here, Window))) dir = here;
        Application.EnableVisualStyles();
        try
        {
            return uninstall ? Uninstall() : Install();
        }
        catch (Exception exc)
        {
            Say("Alpha Vault setup stopped: " + exc.Message, MessageBoxIcon.Warning);
            return 1;
        }
    }

    static bool Quiet { get { return silent || update; } }

    static void Say(string text, MessageBoxIcon icon)
    {
        if (silent) { Console.Error.WriteLine(text); return; }
        MessageBox.Show(text, Name + " Setup", MessageBoxButtons.OK, icon);
    }

    static bool Ask(string text)
    {
        return MessageBox.Show(text, Name + " Setup", MessageBoxButtons.YesNo, MessageBoxIcon.Question) == DialogResult.Yes;
    }

    static string DataFolder()
    {
        return Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData), Name);
    }

    // -- install ---------------------------------------------------------------------------------

    static int Install()
    {
        using (Stream payload = Assembly.GetExecutingAssembly().GetManifestResourceStream("payload.zip"))
        {
            if (payload == null) throw new InvalidOperationException("this file carries no program (it was built without its payload).");
            using (ZipArchive zip = new ZipArchive(payload, ZipArchiveMode.Read))
            {
                version = ReadVersion(zip);
                bool again = File.Exists(Path.Combine(dir, Window));
                if (!Quiet && !Ask((again ? "Update " : "Install ") + Name + " " + version + " for your user account?\n\n" +
                                   "Program:  " + dir + "\nYour data:  " + DataFolder() + "\n\n" +
                                   "Your data (database, keys, settings) is kept when you update or uninstall."))
                    return 2;
                if (update) Thread.Sleep(1500);            // the app that started this update is closing
                if (!CloseRunning()) return 3;
                string fresh = dir + ".installing", old = dir + ".old";
                Remove(fresh);
                Remove(old);
                Working(delegate { Extract(zip, fresh); });
                if (Directory.Exists(dir)) MoveAway(dir, old, fresh);
                Directory.CreateDirectory(Path.GetDirectoryName(dir));
                if (Directory.Exists(dir)) MoveInto(fresh, dir);
                else Directory.Move(fresh, dir);
                Remove(old);
            }
        }
        string self = Assembly.GetExecutingAssembly().Location;
        File.Copy(self, Path.Combine(dir, Uninstaller), true);
        if (!portable)
        {
            Shortcut(Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.Programs), Name + ".lnk"));
            Shortcut(Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.DesktopDirectory), Name + ".lnk"));
            Register();
        }
        if (start) Process.Start(new ProcessStartInfo(Path.Combine(dir, Window)) { WorkingDirectory = dir, UseShellExecute = false });
        else if (!Quiet) Say(Name + " " + version + " is installed. Start it from the Start menu or the desktop.", MessageBoxIcon.Information);
        return 0;
    }

    // The old program leaves as a whole: either all of it moves away or nothing does. A folder that some other
    // program has as its working folder (a browser the app opened, a terminal) cannot be renamed although no file
    // in it is in use: then its contents leave one by one and the folder itself stays. A file that really is in
    // use stops the install, and what had moved comes back.
    static void MoveAway(string from, string to, string fresh)
    {
        for (int i = 0; i < 4; i++)
        {
            try { Directory.Move(from, to); return; }
            catch (IOException) { Thread.Sleep(700); }
            catch (UnauthorizedAccessException) { Thread.Sleep(700); }
        }
        List<string[]> moved = new List<string[]>();
        try
        {
            Directory.CreateDirectory(to);
            foreach (string entry in Directory.GetFileSystemEntries(from))
            {
                string target = Path.Combine(to, Path.GetFileName(entry));
                MoveEntry(entry, target);
                moved.Add(new string[] { entry, target });
            }
        }
        catch (Exception)
        {
            for (int i = moved.Count - 1; i >= 0; i--)
            {
                try { MoveEntry(moved[i][1], moved[i][0]); } catch (Exception) { }
            }
            try { Directory.Delete(to); } catch (Exception) { }          // only when it is empty again
            Remove(fresh);
            throw new InvalidOperationException("a file of the program is in use. Close Alpha Vault and stop the agent " +
                                                "(and a sync that is running), then run setup again.");
        }
    }

    static void MoveInto(string from, string to)
    {
        foreach (string entry in Directory.GetFileSystemEntries(from)) MoveEntry(entry, Path.Combine(to, Path.GetFileName(entry)));
        Remove(from);
    }

    static void MoveEntry(string from, string to)
    {
        if (Directory.Exists(from)) Directory.Move(from, to);
        else File.Move(from, to);
    }

    static string ReadVersion(ZipArchive zip)
    {
        foreach (ZipArchiveEntry entry in zip.Entries)
            if (entry.FullName.Replace('\\', '/').EndsWith("resources/VERSION"))
                using (StreamReader reader = new StreamReader(entry.Open())) return reader.ReadToEnd().Trim();
        return "";
    }

    static void Extract(ZipArchive zip, string target)
    {
        string root = Path.GetFullPath(target) + Path.DirectorySeparatorChar;
        foreach (ZipArchiveEntry entry in zip.Entries)
        {
            string path = Path.GetFullPath(Path.Combine(target, entry.FullName));
            if (!path.StartsWith(root, StringComparison.OrdinalIgnoreCase))
                throw new InvalidOperationException("the payload has a path outside the program folder.");
            if (entry.FullName.EndsWith("/") || entry.FullName.EndsWith("\\")) { Directory.CreateDirectory(path); continue; }
            Directory.CreateDirectory(Path.GetDirectoryName(path));
            entry.ExtractToFile(path, true);
        }
    }

    // A small window with a moving bar while the files are written (a few seconds).
    static void Working(ThreadStart work)
    {
        if (silent) { work(); return; }
        Exception failed = null;
        using (Form form = new Form())
        {
            form.Text = Name + " Setup";
            form.FormBorderStyle = FormBorderStyle.FixedDialog;
            form.ControlBox = false;
            form.StartPosition = FormStartPosition.CenterScreen;
            form.ClientSize = new Size(380, 90);
            Label label = new Label();
            label.Text = "Installing " + Name + " " + version + " ...";
            label.SetBounds(16, 14, 348, 22);
            ProgressBar bar = new ProgressBar();
            bar.Style = ProgressBarStyle.Marquee;
            bar.SetBounds(16, 44, 348, 20);
            form.Controls.Add(label);
            form.Controls.Add(bar);
            form.Shown += delegate
            {
                Thread thread = new Thread(delegate ()
                {
                    try { work(); } catch (Exception exc) { failed = exc; }
                    try { form.BeginInvoke(new MethodInvoker(delegate { form.Close(); })); } catch (Exception) { }
                });
                thread.IsBackground = true;
                thread.Start();
            };
            Application.Run(form);
        }
        if (failed != null) throw failed;
    }

    static void Remove(string folder)
    {
        for (int i = 0; i < 5 && Directory.Exists(folder); i++)
        {
            try { Directory.Delete(folder, true); }
            catch (Exception) { Thread.Sleep(600); }
        }
    }

    // -- the running program ---------------------------------------------------------------------

    // Programs started from the program folder: the window ("Alpha Vault") and the command line ("vault": the
    // dashboard, an agent, a sync).
    static List<Process> Running(string name)
    {
        List<Process> found = new List<Process>();
        string root = dir.TrimEnd('\\') + "\\";
        int me = Process.GetCurrentProcess().Id;
        foreach (Process p in Process.GetProcessesByName(name))
        {
            try
            {
                if (p.Id != me && p.MainModule.FileName.StartsWith(root, StringComparison.OrdinalIgnoreCase)) found.Add(p);
            }
            catch (Exception) { }          // a process of another user, or one that just ended
        }
        return found;
    }

    static bool CloseRunning()
    {
        foreach (Process p in Running("Alpha Vault"))
        {
            try { p.CloseMainWindow(); } catch (Exception) { }          // the same as its Quit button: the dashboard stops
        }
        for (int i = 0; i < 30 && Running("Alpha Vault").Count > 0; i++) Thread.Sleep(500);
        foreach (Process p in Running("Alpha Vault")) { try { p.Kill(); p.WaitForExit(5000); } catch (Exception) { } }
        for (int i = 0; i < 6 && Running("vault").Count > 0; i++) Thread.Sleep(500);
        List<Process> left = Running("vault");
        if (left.Count == 0) return true;
        if (!silent && !Ask("The agent (or a sync) of Alpha Vault is still running.\n\nStop it and go on? It continues where it " +
                            "stopped when you start it again on the dashboard."))
            return false;
        foreach (Process p in left) { try { p.Kill(); p.WaitForExit(5000); } catch (Exception) { } }
        Thread.Sleep(800);
        return true;
    }

    // -- shortcuts and the entry under "Installed apps" ------------------------------------------

    static void Shortcut(string link)
    {
        try
        {
            Type shellType = Type.GetTypeFromProgID("WScript.Shell");
            dynamic shell = Activator.CreateInstance(shellType);
            dynamic shortcut = shell.CreateShortcut(link);
            shortcut.TargetPath = Path.Combine(dir, Window);
            shortcut.WorkingDirectory = dir;
            shortcut.Description = "Alpha Vault: local research vault and alpha agent";
            shortcut.Save();
        }
        catch (Exception) { }              // a missing shortcut is no reason to fail the install
    }

    static void Register()
    {
        using (RegistryKey key = Registry.CurrentUser.CreateSubKey(UninstallKey))
        {
            string uninstaller = Path.Combine(dir, Uninstaller);
            key.SetValue("DisplayName", Name);
            key.SetValue("DisplayVersion", version);
            key.SetValue("Publisher", "Alpha Vault");
            key.SetValue("InstallLocation", dir);
            key.SetValue("DisplayIcon", Path.Combine(dir, Window));
            key.SetValue("UninstallString", "\"" + uninstaller + "\" /uninstall");
            key.SetValue("QuietUninstallString", "\"" + uninstaller + "\" /uninstall /silent");
            key.SetValue("NoModify", 1, RegistryValueKind.DWord);
            key.SetValue("NoRepair", 1, RegistryValueKind.DWord);
            try { key.SetValue("EstimatedSize", (int)(FolderBytes(dir) / 1024), RegistryValueKind.DWord); } catch (Exception) { }
        }
    }

    static long FolderBytes(string folder)
    {
        long total = 0;
        foreach (string file in Directory.GetFiles(folder, "*", SearchOption.AllDirectories)) total += new FileInfo(file).Length;
        return total;
    }

    // -- uninstall -------------------------------------------------------------------------------

    static int Uninstall()
    {
        string self = Assembly.GetExecutingAssembly().Location;
        if (string.Equals(Path.GetDirectoryName(self), dir.TrimEnd('\\'), StringComparison.OrdinalIgnoreCase))
        {
            // A program cannot remove the folder it runs from: a copy in the temporary folder does the work.
            string copy = Path.Combine(Path.GetTempPath(), "alpha-vault-uninstall-" + Process.GetCurrentProcess().Id + ".exe");
            File.Copy(self, copy, true);
            Process.Start(new ProcessStartInfo(copy, "/uninstall \"/dir=" + dir + "\"" + (silent ? " /silent" : "") + (portable ? " /portable" : ""))
                          { UseShellExecute = false });
            return 0;
        }
        if (!File.Exists(Path.Combine(dir, Window)) && !Directory.Exists(dir))
        {
            Say(Name + " is not installed in " + dir + ".", MessageBoxIcon.Information);
            return 0;
        }
        if (!silent && !Ask("Remove " + Name + " from this computer?\n\nProgram: " + dir)) return 2;
        if (!CloseRunning()) return 3;
        bool data = !silent && Directory.Exists(DataFolder()) &&
                    MessageBox.Show("Also delete your data?\n\n" + DataFolder() + "\n\nThat is the database, your keys and your settings. " +
                                    "Choose No to keep them for a later install.", Name + " Setup", MessageBoxButtons.YesNo,
                                    MessageBoxIcon.Warning, MessageBoxDefaultButton.Button2) == DialogResult.Yes;
        Thread.Sleep(500);
        Remove(dir);
        if (!portable)
        {
            try { File.Delete(Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.Programs), Name + ".lnk")); } catch (Exception) { }
            try { File.Delete(Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.DesktopDirectory), Name + ".lnk")); } catch (Exception) { }
            try { Registry.CurrentUser.DeleteSubKeyTree(UninstallKey, false); } catch (Exception) { }
        }
        if (data) Remove(DataFolder());
        if (Directory.Exists(dir)) Say("Some files in " + dir + " are in use and stayed. Delete the folder by hand.", MessageBoxIcon.Warning);
        else if (!silent) Say(Name + " is removed." + (data ? "" : " Your data is kept in " + DataFolder() + "."), MessageBoxIcon.Information);
        return 0;
    }
}
