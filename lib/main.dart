import 'dart:convert';

import 'package:flutter/foundation.dart'
    show kIsWeb, defaultTargetPlatform, TargetPlatform;
import 'package:flutter/material.dart';
import 'package:http/http.dart' as http;
import 'package:shared_preferences/shared_preferences.dart';


const List<String> kCategories = ['Academic', 'Personal', 'Organization'];

// Must match what your Flask app.py reads from the request JSON.
// Open app.py and check: request.get_json()["text"] -> keep 'text'.
const String kRequestKey = 'text';

// Android emulator reaches your PC at 10.0.2.2; desktop/web use localhost.
String get kApiBase {
  if (!kIsWeb && defaultTargetPlatform == TargetPlatform.android) {
    return 'http://10.0.2.2:5000';
  }
  return 'http://127.0.0.1:5000';
}

class Task {
  String id;
  String title;
  String? category;
  DateTime? deadline;
  bool done;

  Task({
    required this.id,
    required this.title,
    this.category,
    this.deadline,
    this.done = false,
  });

  Map<String, dynamic> toJson() => {
        'id': id,
        'title': title,
        'category': category,
        'deadline': deadline?.toIso8601String(),
        'done': done,
      };

  factory Task.fromJson(Map<String, dynamic> j) => Task(
        id: j['id'] as String,
        title: j['title'] as String,
        category: j['category'] as String?,
        deadline:
            j['deadline'] == null ? null : DateTime.parse(j['deadline'] as String),
        done: j['done'] as bool? ?? false,
      );
}

String formatDate(DateTime d) =>
    '${d.year}-${d.month.toString().padLeft(2, '0')}-${d.day.toString().padLeft(2, '0')}';


Future<String> predictCategory(String text) async {
  final res = await http
      .post(
        Uri.parse('$kApiBase/predict'),
        headers: {'Content-Type': 'application/json'},
        body: jsonEncode({kRequestKey: text}),
      )
      .timeout(const Duration(seconds: 5));

  if (res.statusCode != 200) {
    throw Exception('Server returned ${res.statusCode}');
  }
  final data = jsonDecode(res.body);
  final category = data is Map
      ? (data['category'] ?? data['prediction'] ?? data['label'])
      : null;
  if (category is! String || !kCategories.contains(category)) {
    throw Exception('Unexpected response from server');
  }
  return category;
}


void main() => runApp(const TaskWiseApp());

class TaskWiseApp extends StatelessWidget {
  const TaskWiseApp({super.key});

  @override
  Widget build(BuildContext context) {
    return MaterialApp(
      title: 'TaskWise',
      debugShowCheckedModeBanner: false,
      theme: ThemeData(
        colorSchemeSeed: Colors.indigo,
        useMaterial3: true,
      ),
      home: const HomePage(),
    );
  }
}

class HomePage extends StatefulWidget {
  const HomePage({super.key});

  @override
  State<HomePage> createState() => _HomePageState();
}

class _HomePageState extends State<HomePage> {
  final List<Task> _tasks = [];
  bool _loading = true;

  @override
  void initState() {
    super.initState();
    _load();
  }

  Future<void> _load() async {
    try {
      final prefs = await SharedPreferences.getInstance();
      final raw = prefs.getString('tasks');
      if (raw != null) {
        final list = jsonDecode(raw) as List;
        _tasks
          ..clear()
          ..addAll(list.map((e) => Task.fromJson(e as Map<String, dynamic>)));
      }
    } catch (_) {
      // Corrupt or missing data: start with an empty list.
    }
    if (mounted) setState(() => _loading = false);
  }

  Future<void> _save() async {
    final prefs = await SharedPreferences.getInstance();
    await prefs.setString(
        'tasks', jsonEncode(_tasks.map((t) => t.toJson()).toList()));
  }

  Future<void> _openForm([Task? existing]) async {
    final result = await Navigator.push<Task>(
      context,
      MaterialPageRoute(builder: (_) => TaskFormPage(task: existing)),
    );
    if (result == null) return;
    setState(() {
      final i = _tasks.indexWhere((t) => t.id == result.id);
      if (i >= 0) {
        _tasks[i] = result;
      } else {
        _tasks.add(result);
      }
    });
    await _save();
  }

  Future<void> _toggle(Task t, bool? value) async {
    setState(() => t.done = value ?? false);
    await _save();
  }

  Future<void> _delete(Task t) async {
    final ok = await showDialog<bool>(
      context: context,
      builder: (ctx) => AlertDialog(
        title: const Text('Delete task?'),
        content: Text('"${t.title}" will be removed.'),
        actions: [
          TextButton(
              onPressed: () => Navigator.pop(ctx, false),
              child: const Text('Cancel')),
          FilledButton(
              onPressed: () => Navigator.pop(ctx, true),
              child: const Text('Delete')),
        ],
      ),
    );
    if (ok != true) return;
    setState(() => _tasks.removeWhere((x) => x.id == t.id));
    await _save();
  }

  List<Task> _filtered(bool done) {
    final list = _tasks.where((t) => t.done == done).toList();
    list.sort((a, b) {
      if (a.deadline == null && b.deadline == null) return 0;
      if (a.deadline == null) return 1;
      if (b.deadline == null) return -1;
      return a.deadline!.compareTo(b.deadline!);
    });
    return list;
  }

  Widget _buildList(List<Task> tasks, String emptyText) {
    if (tasks.isEmpty) {
      return Center(child: Text(emptyText));
    }
    final today = DateTime.now();
    final startOfToday = DateTime(today.year, today.month, today.day);
    return ListView.separated(
      itemCount: tasks.length,
      separatorBuilder: (_, __) => const Divider(height: 1),
      itemBuilder: (_, i) {
        final t = tasks[i];
        final overdue =
            !t.done && t.deadline != null && t.deadline!.isBefore(startOfToday);
        final parts = <String>[
          if (t.category != null) t.category!,
          if (t.deadline != null) 'Due ${formatDate(t.deadline!)}',
        ];
        return ListTile(
          leading: Checkbox(value: t.done, onChanged: (v) => _toggle(t, v)),
          title: Text(
            t.title,
            style: t.done
                ? const TextStyle(decoration: TextDecoration.lineThrough)
                : null,
          ),
          subtitle: parts.isEmpty
              ? null
              : Text(
                  parts.join('  •  '),
                  style: overdue
                      ? TextStyle(color: Theme.of(context).colorScheme.error)
                      : null,
                ),
          onTap: () => _openForm(t),
          trailing: IconButton(
            icon: const Icon(Icons.delete_outline),
            tooltip: 'Delete',
            onPressed: () => _delete(t),
          ),
        );
      },
    );
  }

  @override
  Widget build(BuildContext context) {
    final pending = _filtered(false);
    final completed = _filtered(true);
    return DefaultTabController(
      length: 2,
      child: Scaffold(
        appBar: AppBar(
          title: const Text('TaskWise'),
          bottom: TabBar(
            tabs: [
              Tab(text: 'Pending (${pending.length})'),
              Tab(text: 'Completed (${completed.length})'),
            ],
          ),
        ),
        body: _loading
            ? const Center(child: CircularProgressIndicator())
            : TabBarView(
                children: [
                  _buildList(pending, 'No pending tasks. Tap + to add one.'),
                  _buildList(completed, 'No completed tasks yet.'),
                ],
              ),
        floatingActionButton: FloatingActionButton(
          onPressed: () => _openForm(),
          tooltip: 'Add task',
          child: const Icon(Icons.add),
        ),
      ),
    );
  }
}

class TaskFormPage extends StatefulWidget {
  final Task? task;
  const TaskFormPage({super.key, this.task});

  @override
  State<TaskFormPage> createState() => _TaskFormPageState();
}

class _TaskFormPageState extends State<TaskFormPage> {
  late final TextEditingController _title;
  String? _category;
  DateTime? _deadline;
  bool _suggesting = false;
  String? _message; // info or error text shown under the category field
  bool _messageIsError = false;
  String? _titleError;

  @override
  void initState() {
    super.initState();
    _title = TextEditingController(text: widget.task?.title ?? '');
    _category = widget.task?.category;
    _deadline = widget.task?.deadline;
  }

  @override
  void dispose() {
    _title.dispose();
    super.dispose();
  }

  Future<void> _suggest() async {
    final text = _title.text.trim();
    if (text.isEmpty) {
      setState(() {
        _titleError = 'Enter a task first';
        _message = null;
      });
      return;
    }
    setState(() {
      _suggesting = true;
      _titleError = null;
      _message = null;
    });
    try {
      final c = await predictCategory(text);
      if (!mounted) return;
      setState(() {
        _category = c;
        _message = 'Suggested: $c. You can change it below.';
        _messageIsError = false;
      });
    } catch (_) {
      if (!mounted) return;
      setState(() {
        _message =
            'Could not get a suggestion. Check that the API is running, or pick a category yourself.';
        _messageIsError = true;
      });
    } finally {
      if (mounted) setState(() => _suggesting = false);
    }
  }

  Future<void> _pickDate() async {
    final now = DateTime.now();
    final picked = await showDatePicker(
      context: context,
      initialDate: _deadline ?? now,
      firstDate: DateTime(now.year - 1),
      lastDate: DateTime(now.year + 5),
    );
    if (picked != null) setState(() => _deadline = picked);
  }

  void _save() {
    final text = _title.text.trim();
    if (text.isEmpty) {
      setState(() => _titleError = 'Title cannot be empty');
      return;
    }
    final t = widget.task;
    Navigator.pop(
      context,
      Task(
        id: t?.id ?? DateTime.now().microsecondsSinceEpoch.toString(),
        title: text,
        category: _category,
        deadline: _deadline,
        done: t?.done ?? false,
      ),
    );
  }

  @override
  Widget build(BuildContext context) {
    final scheme = Theme.of(context).colorScheme;
    return Scaffold(
      appBar: AppBar(
        title: Text(widget.task == null ? 'New task' : 'Edit task'),
      ),
      body: ListView(
        padding: const EdgeInsets.all(16),
        children: [
          TextField(
            controller: _title,
            decoration: InputDecoration(
              labelText: 'Task title or description',
              border: const OutlineInputBorder(),
              errorText: _titleError,
            ),
            minLines: 1,
            maxLines: 3,
            onChanged: (_) {
              if (_titleError != null) setState(() => _titleError = null);
            },
          ),
          const SizedBox(height: 16),
          Row(
            children: [
              Expanded(
                child: DropdownButtonFormField<String>(
                  value: _category,
                  decoration: const InputDecoration(
                    labelText: 'Category',
                    border: OutlineInputBorder(),
                  ),
                  items: kCategories
                      .map((c) => DropdownMenuItem(value: c, child: Text(c)))
                      .toList(),
                  onChanged: (v) => setState(() {
                    _category = v;
                    _message = null;
                  }),
                ),
              ),
              const SizedBox(width: 12),
              FilledButton.tonalIcon(
                onPressed: _suggesting ? null : _suggest,
                icon: _suggesting
                    ? const SizedBox(
                        width: 16,
                        height: 16,
                        child: CircularProgressIndicator(strokeWidth: 2),
                      )
                    : const Icon(Icons.auto_awesome),
                label: const Text('Suggest'),
              ),
            ],
          ),
          if (_message != null)
            Padding(
              padding: const EdgeInsets.only(top: 8),
              child: Text(
                _message!,
                style: TextStyle(
                  color: _messageIsError ? scheme.error : scheme.primary,
                ),
              ),
            ),
          const SizedBox(height: 16),
          ListTile(
            contentPadding: EdgeInsets.zero,
            leading: const Icon(Icons.event),
            title: Text(_deadline == null
                ? 'No deadline'
                : 'Deadline: ${formatDate(_deadline!)}'),
            trailing: Row(
              mainAxisSize: MainAxisSize.min,
              children: [
                if (_deadline != null)
                  IconButton(
                    icon: const Icon(Icons.clear),
                    tooltip: 'Remove deadline',
                    onPressed: () => setState(() => _deadline = null),
                  ),
                TextButton(onPressed: _pickDate, child: const Text('Set')),
              ],
            ),
          ),
          const SizedBox(height: 24),
          FilledButton(onPressed: _save, child: const Text('Save task')),
        ],
      ),
    );
  }
}
