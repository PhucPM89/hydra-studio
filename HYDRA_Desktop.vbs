Set FSO = CreateObject("Scripting.FileSystemObject")
AppDir = FSO.GetParentFolderName(WScript.ScriptFullName)
Set WshShell = CreateObject("WScript.Shell")
WshShell.CurrentDirectory = AppDir
WshShell.Run "pythonw """ & AppDir & "\hydra_desktop.py""", 0, False
