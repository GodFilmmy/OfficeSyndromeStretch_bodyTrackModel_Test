import 'dart:async';
import 'dart:math' as math;
import 'dart:typed_data';

import 'package:camera/camera.dart';
import 'package:flutter/material.dart';
import 'package:google_mlkit_pose_detection/google_mlkit_pose_detection.dart';

const int _holdDurationSeconds = 5;
const int _targetReps = 5;

Future<void> main() async {
  WidgetsFlutterBinding.ensureInitialized();
  runApp(const StretchApp());
}

class StretchApp extends StatelessWidget {
  const StretchApp({super.key});

  @override
  Widget build(BuildContext context) => MaterialApp(
        debugShowCheckedModeBanner: false,
        theme: ThemeData.dark(useMaterial3: true),
        home: const StretchScreen(),
      );
}

class StretchScreen extends StatefulWidget {
  const StretchScreen({super.key});
  @override
  State<StretchScreen> createState() => _StretchScreenState();
}

class _StretchScreenState extends State<StretchScreen> {
  CameraController? _camera;
  final PoseDetector _detector = PoseDetector(
    options: PoseDetectorOptions(mode: PoseDetectionMode.stream),
  );
  bool _isProcessing = false;
  bool _finished = false;
  bool _cooldown = false;
  bool _correct = false;
  int _completedReps = 0;
  int _secondsLeft = _holdDurationSeconds;
  Timer? _timer;
  List<Pose> _poses = [];
  double? _leftHipAngle, _leftElbowAngle, _rightHipAngle, _rightElbowAngle;
  String? _error;

  @override
  void initState() {
    super.initState();
    _initializeCamera();
  }

  Future<void> _initializeCamera() async {
    try {
      final cameras = await availableCameras();
      final front = cameras.firstWhere((c) => c.lensDirection == CameraLensDirection.front);
      final controller = CameraController(front, ResolutionPreset.medium,
          enableAudio: false, imageFormatGroup: ImageFormatGroup.nv21);
      await controller.initialize();
      await controller.startImageStream(_processFrame);
      if (mounted) setState(() => _camera = controller);
    } catch (e) {
      if (mounted) setState(() => _error = 'Camera unavailable: $e');
    }
  }

  InputImage? _inputImage(CameraImage image) {
    final camera = _camera;
    if (camera == null) return null;
    final rotation = InputImageRotationValue.fromRawValue(
      camera.description.sensorOrientation,
    );
    final format = InputImageFormatValue.fromRawValue(image.format.raw);
    if (rotation == null || format == null || image.planes.isEmpty) return null;
    final bytes = image.planes.length == 1
        ? image.planes.first.bytes
        : _combinePlanes(image.planes);
    return InputImage.fromBytes(
      bytes: bytes,
      metadata: InputImageMetadata(
        size: Size(image.width.toDouble(), image.height.toDouble()),
        rotation: rotation,
        format: format,
        bytesPerRow: image.planes.first.bytesPerRow,
      ),
    );
  }

  Uint8List _combinePlanes(List<Plane> planes) {
    final builder = BytesBuilder(copy: false);
    for (final plane in planes) {
      builder.add(plane.bytes);
    }
    return builder.takeBytes();
  }

  Future<void> _processFrame(CameraImage image) async {
    if (_isProcessing || _finished || _cooldown) return;
    _isProcessing = true;
    try {
      final input = _inputImage(image);
      if (input == null) return;
      final poses = await _detector.processImage(input);
      final pose = poses.isEmpty ? null : poses.first;
      final result = pose == null ? null : _evaluate(pose);
      if (!mounted || _finished || _cooldown) return;
      setState(() {
        _poses = poses;
        _leftHipAngle = result?.$1;
        _leftElbowAngle = result?.$2;
        _rightHipAngle = result?.$3;
        _rightElbowAngle = result?.$4;
        _correct = result?.$5 ?? false;
      });
      _syncTimer(_correct);
    } catch (_) {
      // Ignore a malformed frame and continue with the next camera image.
    } finally {
      _isProcessing = false;
    }
  }

  (double, double, double, double, bool)? _evaluate(Pose pose) {
    final lHip = pose.landmarks[PoseLandmarkType.leftHip];
    final lShoulder = pose.landmarks[PoseLandmarkType.leftShoulder];
    final lElbow = pose.landmarks[PoseLandmarkType.leftElbow];
    final lWrist = pose.landmarks[PoseLandmarkType.leftWrist];
    final rHip = pose.landmarks[PoseLandmarkType.rightHip];
    final rShoulder = pose.landmarks[PoseLandmarkType.rightShoulder];
    final rElbow = pose.landmarks[PoseLandmarkType.rightElbow];
    final rWrist = pose.landmarks[PoseLandmarkType.rightWrist];
    if ([lHip, lShoulder, lElbow, lWrist, rHip, rShoulder, rElbow, rWrist].contains(null)) return null;
    final leftHipAngle = _angle(lHip!, lShoulder!, lElbow!);
    final leftElbowAngle = _angle(lShoulder, lElbow, lWrist!);
    final rightHipAngle = _angle(rHip!, rShoulder!, rElbow!);
    final rightElbowAngle = _angle(rShoulder, rElbow, rWrist!);
    final good = leftHipAngle >= 140 && rightHipAngle >= 140 &&
        leftElbowAngle >= 135 && rightElbowAngle >= 135 &&
        lWrist.y < lShoulder.y && rWrist.y < rShoulder.y;
    return (leftHipAngle, leftElbowAngle, rightHipAngle, rightElbowAngle, good);
  }

  double _angle(PoseLandmark a, PoseLandmark vertex, PoseLandmark c) {
    final first = math.atan2(a.y - vertex.y, a.x - vertex.x);
    final second = math.atan2(c.y - vertex.y, c.x - vertex.x);
    var degrees = (first - second).abs() * 180 / math.pi;
    if (degrees > 180) degrees = 360 - degrees;
    return degrees;
  }

  void _syncTimer(bool good) {
    if (!good) {
      _timer?.cancel();
      if (_secondsLeft != _holdDurationSeconds) {
        setState(() => _secondsLeft = _holdDurationSeconds);
      }
      return;
    }
    if (_timer != null) return;
    _timer = Timer.periodic(const Duration(seconds: 1), (timer) {
      if (!mounted) return;
      if (_secondsLeft <= 1) {
        timer.cancel();
        _timer = null;
        _completeRep();
      } else {
        setState(() => _secondsLeft--);
      }
    });
  }

  Future<void> _completeRep() async {
    final reps = _completedReps + 1;
    if (reps >= _targetReps) {
      setState(() { _completedReps = _targetReps; _finished = true; _correct = false; });
      await _stopCameraStream();
      return;
    }
    setState(() {
      _completedReps = reps;
      _cooldown = true;
      _secondsLeft = _holdDurationSeconds;
      _correct = false;
    });
    await Future<void>.delayed(const Duration(seconds: 2));
    if (mounted) setState(() => _cooldown = false);
  }

  Future<void> _stopCameraStream() async {
    final camera = _camera;
    if (camera != null && camera.value.isStreamingImages) await camera.stopImageStream();
  }

  Future<void> _restart() async {
    _timer?.cancel(); _timer = null;
    setState(() {
      _finished = false;
      _completedReps = 0;
      _secondsLeft = _holdDurationSeconds;
      _cooldown = false;
      _correct = false;
      _poses = [];
    });
    final camera = _camera;
    if (camera != null && !camera.value.isStreamingImages) await camera.startImageStream(_processFrame);
  }

  @override
  void dispose() {
    _timer?.cancel();
    _camera?.dispose();
    _detector.close();
    super.dispose();
  }

  @override
  Widget build(BuildContext context) {
    final camera = _camera;
    final previewSize = camera?.value.previewSize;
    final isPortrait = MediaQuery.orientationOf(context) == Orientation.portrait;
    final imageSize = previewSize == null
        ? Size.zero
        : (isPortrait
            ? Size(previewSize.height, previewSize.width)
            : Size(previewSize.width, previewSize.height));
    return Scaffold(
      backgroundColor: Colors.black,
      body: Stack(fit: StackFit.expand, children: [
        if (_finished)
          Center(child: Column(mainAxisSize: MainAxisSize.min, children: [
            const Text('Finish!', style: TextStyle(fontSize: 44, fontWeight: FontWeight.bold)),
            const SizedBox(height: 8),
            Text('$_completedReps / $_targetReps reps  •  ${_holdDurationSeconds}s each', style: const TextStyle(fontSize: 16)),
            const SizedBox(height: 20),
            FilledButton(onPressed: _restart, child: const Text('Restart')),
          ]))
        else if (camera?.value.isInitialized == true)
          ClipRect(
            child: OverflowBox(
              alignment: Alignment.center,
              minWidth: 0,
              minHeight: 0,
              maxWidth: double.infinity,
              maxHeight: double.infinity,
              child: FittedBox(
                fit: BoxFit.cover,
                child: SizedBox(
                  width: imageSize.width,
                  height: imageSize.height,
                  child: Stack(fit: StackFit.expand, children: [
                    CameraPreview(camera!),
                    CustomPaint(painter: PosePainter(
                      _poses,
                      imageSize,
                      mirrored: camera.description.lensDirection == CameraLensDirection.front,
                    )),
                  ]),
                ),
              ),
            ),
          )
        else
          Center(child: Text(_error ?? 'Opening camera…', textAlign: TextAlign.center)),
        if (!_finished) ...[
          SafeArea(child: Align(alignment: Alignment.topCenter, child: Padding(
            padding: const EdgeInsets.all(16),
            child: Column(mainAxisSize: MainAxisSize.min, children: [
              Text('Stretch  •  $_completedReps / $_targetReps', style: const TextStyle(fontSize: 20, fontWeight: FontWeight.bold)),
              const SizedBox(height: 12),
              Container(width: double.infinity, padding: const EdgeInsets.symmetric(vertical: 12),
                decoration: BoxDecoration(color: _cooldown ? Colors.blueGrey : (_correct ? Colors.green : Colors.red), borderRadius: BorderRadius.circular(12)),
                child: Text(_cooldown ? 'Rep done! Lower arms / get ready' : (_correct ? 'Good pose! Hold...' : 'User not doing right'), textAlign: TextAlign.center, style: const TextStyle(fontWeight: FontWeight.bold))),
              const SizedBox(height: 8),
              Text(_cooldown ? 'Get ready' : 'Hold: $_secondsLeft s', style: const TextStyle(fontSize: 18)),
            ]),
          ))),
          Positioned(left: 12, bottom: 24, child: SafeArea(child: Container(padding: const EdgeInsets.all(10), color: Colors.black54,
            child: Text('L shoulder: ${_fmt(_leftHipAngle)}°  elbow: ${_fmt(_leftElbowAngle)}°\nR shoulder: ${_fmt(_rightHipAngle)}°  elbow: ${_fmt(_rightElbowAngle)}°', style: const TextStyle(fontSize: 13))))),
        ],
      ]),
    );
  }

  String _fmt(double? value) => value?.toStringAsFixed(0) ?? '--';
}

class PosePainter extends CustomPainter {
  PosePainter(this.poses, this.imageSize, {required this.mirrored});
  final List<Pose> poses;
  final Size imageSize;
  final bool mirrored;
  static const links = [
    (PoseLandmarkType.leftShoulder, PoseLandmarkType.leftElbow),
    (PoseLandmarkType.leftElbow, PoseLandmarkType.leftWrist),
    (PoseLandmarkType.rightShoulder, PoseLandmarkType.rightElbow),
    (PoseLandmarkType.rightElbow, PoseLandmarkType.rightWrist),
    (PoseLandmarkType.leftShoulder, PoseLandmarkType.rightShoulder),
    (PoseLandmarkType.leftShoulder, PoseLandmarkType.leftHip),
    (PoseLandmarkType.rightShoulder, PoseLandmarkType.rightHip),
  ];
  @override
  void paint(Canvas canvas, Size size) {
    if (imageSize.isEmpty) return;
    Offset point(PoseLandmark p) => Offset(
          mirrored ? size.width - p.x : p.x,
          p.y,
        );
    final line = Paint()..color = Colors.yellow..strokeWidth = 4..strokeCap = StrokeCap.round;
    final dot = Paint()..color = Colors.yellow;
    for (final pose in poses) {
      for (final (a, b) in links) {
        final p = pose.landmarks[a], q = pose.landmarks[b];
        if (p != null && q != null) canvas.drawLine(point(p), point(q), line);
      }
      for (final landmark in pose.landmarks.values) {
        canvas.drawCircle(point(landmark), 5, dot);
      }
    }
  }
  @override
  bool shouldRepaint(covariant PosePainter oldDelegate) =>
      oldDelegate.poses != poses ||
      oldDelegate.imageSize != imageSize ||
      oldDelegate.mirrored != mirrored;
}
