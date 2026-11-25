using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.Windows.Forms;

internal static class PortableStop
{
    [STAThread]
    private static void Main()
    {
        var processIds = new HashSet<int>();
        try
        {
            var startInfo = new ProcessStartInfo
            {
                FileName = "netstat.exe",
                Arguments = "-ano -p tcp",
                UseShellExecute = false,
                RedirectStandardOutput = true,
                CreateNoWindow = true
            };
            using (Process process = Process.Start(startInfo))
            {
                string output = process.StandardOutput.ReadToEnd();
                process.WaitForExit();
                foreach (string line in output.Split('\n'))
                {
                    string trimmed = line.Trim();
                    if (!trimmed.Contains(":7860") || !trimmed.Contains("LISTENING"))
                    {
                        continue;
                    }
                    string[] parts = trimmed.Split(
                        (char[])null,
                        StringSplitOptions.RemoveEmptyEntries);
                    int processId;
                    if (parts.Length > 0
                        && int.TryParse(parts[parts.Length - 1], out processId))
                    {
                        processIds.Add(processId);
                    }
                }
            }
        }
        catch (Exception error)
        {
            MessageBox.Show(
                "无法检查后台服务：" + error.Message,
                "停止失败",
                MessageBoxButtons.OK,
                MessageBoxIcon.Error);
            return;
        }

        if (processIds.Count == 0)
        {
            MessageBox.Show(
                "后台服务当前没有运行。",
                "隐私保护人脸表情识别",
                MessageBoxButtons.OK,
                MessageBoxIcon.Information);
            return;
        }

        try
        {
            foreach (int processId in processIds)
            {
                Process.GetProcessById(processId).Kill();
            }
            MessageBox.Show(
                "后台服务已停止。",
                "隐私保护人脸表情识别",
                MessageBoxButtons.OK,
                MessageBoxIcon.Information);
        }
        catch (Exception error)
        {
            MessageBox.Show(
                "部分后台进程可能没有停止：" + error.Message,
                "停止失败",
                MessageBoxButtons.OK,
                MessageBoxIcon.Error);
        }
    }
}
