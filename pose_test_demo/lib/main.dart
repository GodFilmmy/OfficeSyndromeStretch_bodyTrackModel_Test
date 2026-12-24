import 'dart:async';
import 'dart:math' as math;
import 'dart:typed_data';

import 'package:camera/camera.dart';
import 'package:flutter/material.dart';
import 'package:google_mlkit_pose_detection/google_mlkit_pose_detection.dart';

const int _holdDurationSeconds = 5;
const int _targetReps = 5;
const Duration _movementStableDuration = Duration(milliseconds: 800);

enum ExerciseStage { armsStretch, openCloseHands, allCompleted }
enum HandMovementState {
  waitingForOpen,
  openDetected,
  waitingForClose,
  closeDetected,
  waitingForOpenAgain,
  repCompleted,
}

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
  Timer? _cooldownTimer;
  List<Pose> _poses = [];
  double? _leftHipAngle, _leftElbowAngle, _rightHipAngle, _rightElbowAngle;
  String? _error;
  ExerciseStage _stage = ExerciseStage.armsStretch;
  HandMovementState _movement = HandMovementState.waitingForOpen;
  DateTime? _stableSince;
  String _movementFeedback = 'Move your hands beside your head';
  bool _openPosition = false;
  bool _closePosition = false;
  Offset? _headTarget;
  double? _targetShoulderWidth;
  final Map<PoseLandmarkType, Offset> _smoothedLandmarks = {};
  _HandPose? _debugHandPose;
  int _stableMilliseconds = 0;
  DateTime? _closeCandidateLostAt;

  @override
  void initState() {
    super.initState();
    _initializeCamera();
  }

  Future<void> _initializeCamera() async {
    try {
      final cameras = await availableCameras();
      if (cameras.isEmpty) throw StateError('No cameras found');
      final front = cameras.firstWhere((c) => c.lensDirection == CameraLensDirection.front,
          orElse: () => cameras.first);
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
    final rotation = InputImageRotationValue.fromRawValue(camera.description.sensorOrientation);
    final format = InputImageFormatValue.fromRawValue(image.format.raw);
    if (rotation == null || format == null || image.planes.isEmpty) return null;
    final bytes = image.planes.length == 1 ? image.planes.first.bytes : _combinePlanes(image.planes);
    return InputImage.fromBytes(bytes: bytes, metadata: InputImageMetadata(
      size: Size(image.width.toDouble(), image.height.toDouble()), rotation: rotation,
      format: format, bytesPerRow: image.planes.first.bytesPerRow,
    ));
  }

  Uint8List _combinePlanes(List<Plane> planes) {
    final builder = BytesBuilder(copy: false);
    for (final plane in planes) { builder.add(plane.bytes); }
    return builder.takeBytes();
  }

  Future<void> _processFrame(CameraImage image) async {
    if (_isProcessing || _stage == ExerciseStage.allCompleted) return;
    _isProcessing = true;
    try {
      final input = _inputImage(image);
      if (input == null) return;
      final poses = await _detector.processImage(input);
      final pose = poses.isEmpty ? null : poses.first;
      if (!mounted) return;
      if (_stage == ExerciseStage.armsStretch) {
        final result = pose == null ? null : _evaluateStretch(pose);
        setState(() {
          _poses = poses;
          _leftHipAngle = result?.$1; _leftElbowAngle = result?.$2;
          _rightHipAngle = result?.$3; _rightElbowAngle = result?.$4;
          _correct = result?.$5 ?? false;
        });
        _syncTimer(_correct);
      } else {
        final result = pose == null ? null : _evaluateHands(pose);
        setState(() {
          _poses = poses;
          _openPosition = result?.open ?? false;
          _closePosition = result?.close ?? false;
          _headTarget = result?.head;
          _targetShoulderWidth = result?.shoulderWidth;
          _debugHandPose = result;
        });
        _advanceMovement(result);
      }
    } catch (_) {
      // Ignore a malformed frame and continue with the next camera image.
    } finally {
      _isProcessing = false;
    }
  }

  (double, double, double, double, bool)? _evaluateStretch(Pose pose) {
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
    final good = leftHipAngle >= 140 && rightHipAngle >= 140 && leftElbowAngle >= 135 && rightElbowAngle >= 135 && lWrist.y < lShoulder.y && rWrist.y < rShoulder.y;
    return (leftHipAngle, leftElbowAngle, rightHipAngle, rightElbowAngle, good);
  }

  _HandPose? _evaluateHands(Pose pose) {
    PoseLandmark? lm(PoseLandmarkType type) => pose.landmarks[type];
    final ls = lm(PoseLandmarkType.leftShoulder), rs = lm(PoseLandmarkType.rightShoulder);
    final le = lm(PoseLandmarkType.leftElbow), re = lm(PoseLandmarkType.rightElbow);
    final lw = lm(PoseLandmarkType.leftWrist), rw = lm(PoseLandmarkType.rightWrist);
    final nose = lm(PoseLandmarkType.nose);
    final landmarks = [ls, rs, le, re, lw, rw, nose];
    if (landmarks.contains(null) || landmarks.any((p) => p!.likelihood < .45)) return null;
    Offset smooth(PoseLandmarkType type, PoseLandmark landmark) {
      final current = Offset(landmark.x, landmark.y);
      final previous = _smoothedLandmarks[type];
      final value = previous == null ? current : Offset.lerp(previous, current, .35)!;
      _smoothedLandmarks[type] = value;
      return value;
    }
    final lsp = smooth(PoseLandmarkType.leftShoulder, ls!);
    final rsp = smooth(PoseLandmarkType.rightShoulder, rs!);
    final lep = smooth(PoseLandmarkType.leftElbow, le!);
    final rep = smooth(PoseLandmarkType.rightElbow, re!);
    final lwp = smooth(PoseLandmarkType.leftWrist, lw!);
    final rwp = smooth(PoseLandmarkType.rightWrist, rw!);
    final nosep = smooth(PoseLandmarkType.nose, nose!);
    final shoulderWidth = math.sqrt(math.pow(lsp.dx - rsp.dx, 2) + math.pow(lsp.dy - rsp.dy, 2));
    if (shoulderWidth < 20) return null;
    final wristDistance = math.sqrt(math.pow(lwp.dx - rwp.dx, 2) + math.pow(lwp.dy - rwp.dy, 2)) / shoulderWidth;
    final leftElbow = _anglePoints(lsp, lep, lwp);
    final rightElbow = _anglePoints(rsp, rep, rwp);
    final elbowsBent = leftElbow >= 45 && leftElbow <= 145 && rightElbow >= 45 && rightElbow <= 145;
    final wristsAboveShoulders = lwp.dy < lsp.dy + shoulderWidth * .35 && rwp.dy < rsp.dy + shoulderWidth * .35;
    final handsApart = wristDistance >= 1.05;
    final head = Offset((lsp.dx + rsp.dx) / 2, nosep.dy);
    final handsNearHead = (lwp.dx - head.dx).abs() < shoulderWidth * 1.55 && (rwp.dx - head.dx).abs() < shoulderWidth * 1.55 &&
        (lwp.dy - head.dy).abs() < shoulderWidth * 1.45 && (rwp.dy - head.dy).abs() < shoulderWidth * 1.45;
    final open = elbowsBent && wristsAboveShoulders && handsApart && handsNearHead;
    final target = Offset(head.dx, head.dy - shoulderWidth * 1.05);
    final wristMidpoint = Offset((lwp.dx + rwp.dx) / 2, (lwp.dy + rwp.dy) / 2);
    final targetDistance = math.sqrt(math.pow(wristMidpoint.dx - target.dx, 2) + math.pow(wristMidpoint.dy - target.dy, 2)) / shoulderWidth;
    final elbowSpan = math.sqrt(math.pow(lep.dx - rep.dx, 2) + math.pow(lep.dy - rep.dy, 2)) / shoulderWidth;
    final elbowsRemainOut = elbowSpan >= wristDistance + .15;
    final close = wristDistance <= .75 && targetDistance <= .65 && elbowsRemainOut;
    return _HandPose(open: open, close: close, head: head, shoulderWidth: shoulderWidth,
      leftWrist: lwp, rightWrist: rwp, normalizedWristDistance: wristDistance,
      targetDistance: targetDistance, elbowSpan: elbowSpan);
  }

  double _anglePoints(Offset a, Offset vertex, Offset c) {
    final first = math.atan2(a.dy - vertex.dy, a.dx - vertex.dx);
    final second = math.atan2(c.dy - vertex.dy, c.dx - vertex.dx);
    var degrees = (first - second).abs() * 180 / math.pi;
    if (degrees > 180) degrees = 360 - degrees;
    return degrees;
  }

  void _advanceMovement(_HandPose? pose) {
    if (pose == null) {
      if (_movement == HandMovementState.waitingForClose && _stableSince != null) {
        _closeCandidateLostAt ??= DateTime.now();
        if (DateTime.now().difference(_closeCandidateLostAt!) < const Duration(milliseconds: 180)) {
          _stableMilliseconds = DateTime.now().difference(_stableSince!).inMilliseconds;
          return;
        }
      }
      _stableSince = null;
      _closeCandidateLostAt = null;
      _stableMilliseconds = 0;
      if (mounted) setState(() => _movementFeedback = 'Step into view so both arms are visible');
      return;
    }
    final wantsOpen = _movement == HandMovementState.waitingForOpen || _movement == HandMovementState.waitingForOpenAgain;
    final desired = wantsOpen ? pose.open : pose.close;
    if (!desired) {
      if (!wantsOpen && _stableSince != null) {
        _closeCandidateLostAt ??= DateTime.now();
        if (DateTime.now().difference(_closeCandidateLostAt!) < const Duration(milliseconds: 180)) {
          _stableMilliseconds = DateTime.now().difference(_stableSince!).inMilliseconds;
          return;
        }
      }
      _stableSince = null;
      _closeCandidateLostAt = null;
      _stableMilliseconds = 0;
      final message = wantsOpen ? 'Move your hands beside your head' : 'Move your hands closer';
      if (_movementFeedback != message && mounted) setState(() => _movementFeedback = message);
      return;
    }
    final now = DateTime.now();
    _closeCandidateLostAt = null;
    _stableSince ??= now;
    _stableMilliseconds = now.difference(_stableSince!).inMilliseconds;
    if (now.difference(_stableSince!) < _movementStableDuration) {
      final feedback = wantsOpen ? 'Hold still…' : 'Correct! Hold still...';
      if (_movementFeedback != feedback && mounted) setState(() => _movementFeedback = feedback);
      return;
    }
    _stableSince = null;
    _stableMilliseconds = 0;
    setState(() {
      _movementFeedback = 'Correct!';
      switch (_movement) {
        case HandMovementState.waitingForOpen:
          _movement = HandMovementState.openDetected;
          _movement = HandMovementState.waitingForClose;
          break;
        case HandMovementState.waitingForClose:
          _movement = HandMovementState.closeDetected;
          _movement = HandMovementState.waitingForOpenAgain;
          break;
        case HandMovementState.waitingForOpenAgain:
          _movement = HandMovementState.repCompleted;
          _completedReps++;
          if (_completedReps >= _targetReps) {
            _stage = ExerciseStage.allCompleted;
            _finished = true;
          } else {
            _movement = HandMovementState.waitingForOpen;
          }
          break;
        case HandMovementState.openDetected:
        case HandMovementState.closeDetected:
        case HandMovementState.repCompleted:
          break;
      }
    });
  }

  double _angle(PoseLandmark a, PoseLandmark vertex, PoseLandmark c) {
    final first = math.atan2(a.y - vertex.y, a.x - vertex.x);
    final second = math.atan2(c.y - vertex.y, c.x - vertex.x);
    var degrees = (first - second).abs() * 180 / math.pi;
    if (degrees > 180) degrees = 360 - degrees;
    return degrees;
  }

  void _syncTimer(bool good) {
    if (_finished || _cooldown) return;
    if (!good) {
      _timer?.cancel(); _timer = null;
      if (_secondsLeft != _holdDurationSeconds && mounted) setState(() => _secondsLeft = _holdDurationSeconds);
      return;
    }
    if (_timer != null) return;
    _timer = Timer.periodic(const Duration(seconds: 1), (timer) {
      if (!mounted) return;
      if (_secondsLeft <= 1) { timer.cancel(); _timer = null; _completeStretchRep(); }
      else { setState(() => _secondsLeft--); }
    });
  }

  void _completeStretchRep() {
    final reps = _completedReps + 1;
    setState(() {
      _completedReps = reps;
      _correct = false;
      _secondsLeft = _holdDurationSeconds;
      if (reps >= _targetReps) { _completedReps = _targetReps; _finished = true; }
      else { _cooldown = true; }
    });
    if (reps >= _targetReps) return;
    _cooldownTimer?.cancel();
    _cooldownTimer = Timer(const Duration(seconds: 2), () {
      if (mounted && _stage == ExerciseStage.armsStretch) setState(() => _cooldown = false);
    });
  }

  void _nextExercise() {
    _timer?.cancel(); _timer = null;
    _cooldownTimer?.cancel(); _cooldownTimer = null;
    setState(() {
      _stage = ExerciseStage.openCloseHands;
      _finished = false;
      _cooldown = false;
      _correct = false;
      _completedReps = 0;
      _movement = HandMovementState.waitingForOpen;
      _stableSince = null;
      _movementFeedback = 'Move your hands beside your head';
      _openPosition = false; _closePosition = false;
    });
  }

  Future<void> _restart() async {
    _timer?.cancel(); _timer = null;
    _cooldownTimer?.cancel(); _cooldownTimer = null;
    setState(() {
      _stage = ExerciseStage.armsStretch;
      _finished = false; _completedReps = 0;
      _secondsLeft = _holdDurationSeconds; _cooldown = false; _correct = false;
      _poses = []; _movement = HandMovementState.waitingForOpen; _stableSince = null;
      _movementFeedback = 'Move your hands beside your head'; _openPosition = false; _closePosition = false;
    });
  }

  @override
  void dispose() {
    _timer?.cancel(); _cooldownTimer?.cancel();
    _camera?.dispose(); _detector.close();
    super.dispose();
  }

  @override
  Widget build(BuildContext context) {
    final camera = _camera;
    final previewSize = camera?.value.previewSize;
    final isPortrait = MediaQuery.orientationOf(context) == Orientation.portrait;
    final imageSize = previewSize == null ? Size.zero : (isPortrait ? Size(previewSize.height, previewSize.width) : Size(previewSize.width, previewSize.height));
    final stretchDone = _stage == ExerciseStage.armsStretch && _finished;
    final allDone = _stage == ExerciseStage.allCompleted;
    return Scaffold(
      backgroundColor: Colors.black,
      body: Stack(fit: StackFit.expand, children: [
        if (allDone)
          Center(child: Column(mainAxisSize: MainAxisSize.min, children: [
            const Icon(Icons.check_circle, color: Colors.green, size: 72),
            const SizedBox(height: 12),
            const Text('Both exercises completed!', textAlign: TextAlign.center, style: TextStyle(fontSize: 32, fontWeight: FontWeight.bold)),
            const SizedBox(height: 8), const Text('You completed all 10 repetitions.'),
            const SizedBox(height: 20), FilledButton(onPressed: _restart, child: const Text('Restart')),
          ]))
        else if (camera?.value.isInitialized == true)
          ClipRect(child: LayoutBuilder(builder: (context, constraints) {
            const previewPadding = EdgeInsets.fromLTRB(32, 130, 32, 110);
            final viewport = Size(
              math.max(0, constraints.maxWidth - previewPadding.horizontal),
              math.max(0, constraints.maxHeight - previewPadding.vertical),
            );
            final scale = imageSize.isEmpty
                ? 1.0
                : math.min(viewport.width / imageSize.width,
                    viewport.height / imageSize.height);
            final displayed = imageSize * scale;
            final offset = Offset(
              previewPadding.left + (viewport.width - displayed.width) / 2,
              previewPadding.top + (viewport.height - displayed.height) / 2,
            );
            final mirrored = camera!.description.lensDirection == CameraLensDirection.front;
            return Stack(fit: StackFit.expand, children: [
              Positioned(left: offset.dx, top: offset.dy, width: displayed.width, height: displayed.height,
                child: Stack(fit: StackFit.expand, children: [
                  CameraPreview(camera),
                  CustomPaint(painter: PosePainter(_poses, imageSize, mirrored: mirrored)),
                  if (_stage == ExerciseStage.openCloseHands)
                    CustomPaint(painter: TargetPainter(
                      mode: _movement == HandMovementState.waitingForClose ? TargetMode.close : TargetMode.open,
                      head: _headTarget, shoulderWidth: _targetShoulderWidth,
                      imageSize: imageSize, mirrored: mirrored,
                      openCorrect: _openPosition, closeCorrect: _closePosition,
                    )),
                ])),
            ]);
          }))
        else Center(child: Text(_error ?? 'Opening camera…', textAlign: TextAlign.center)),
        if (!allDone) ...[
          SafeArea(child: Align(alignment: Alignment.topCenter, child: Padding(
            padding: const EdgeInsets.all(16), child: Column(mainAxisSize: MainAxisSize.min, children: [
              Text(_stage == ExerciseStage.armsStretch ? 'Arms Stretch  •  $_completedReps / $_targetReps' : 'Open & Close Hands  •  ${_completedReps + 1 > _targetReps ? _targetReps : _completedReps + 1} / $_targetReps', style: const TextStyle(fontSize: 20, fontWeight: FontWeight.bold)),
              const SizedBox(height: 12),
              if (_stage == ExerciseStage.armsStretch)
                Container(width: double.infinity, padding: const EdgeInsets.symmetric(vertical: 12), decoration: BoxDecoration(color: _cooldown ? Colors.blueGrey : (_correct ? Colors.green : Colors.red), borderRadius: BorderRadius.circular(12)),
                  child: Text(_cooldown ? 'Rep done! Lower arms / get ready' : (_correct ? 'Good pose! Hold...' : 'Raise both arms and hold'), textAlign: TextAlign.center, style: const TextStyle(fontWeight: FontWeight.bold)))
              else ...[
                Text(_movement == HandMovementState.waitingForClose ? 'CLOSE' : 'OPEN', style: const TextStyle(fontSize: 26, fontWeight: FontWeight.bold)),
                const SizedBox(height: 5),
                Container(width: double.infinity, padding: const EdgeInsets.symmetric(vertical: 12), decoration: BoxDecoration(color: _movementFeedback.startsWith('Correct!') ? Colors.green : Colors.black87, borderRadius: BorderRadius.circular(12)),
                  child: Text(_movementFeedback, textAlign: TextAlign.center, style: const TextStyle(fontWeight: FontWeight.bold))),
              ],
              if (_stage == ExerciseStage.armsStretch) ...[const SizedBox(height: 8), Text(_cooldown ? 'Get ready' : 'Hold: $_secondsLeft s', style: const TextStyle(fontSize: 18))],
              if (_stage == ExerciseStage.armsStretch && !stretchDone) ...[
                const SizedBox(height: 8),
                TextButton(onPressed: _nextExercise, child: const Text('Skip to Exercise 2')),
              ],
              if (stretchDone) ...[const SizedBox(height: 14), FilledButton.icon(onPressed: _nextExercise, icon: const Icon(Icons.arrow_forward), label: const Text('NEXT'))],
            ]),
          ))),
          Positioned(
            top: 132,
            right: 12,
            child: SafeArea(
              bottom: false,
              child: _referencePoseCard(
                _stage == ExerciseStage.armsStretch
                    ? 'tutorial_pic/Arm_stretches1.jpeg'
                    : (_movement == HandMovementState.waitingForClose
                        ? 'tutorial_pic/Chest_fly/CLOSE.jpeg'
                        : 'tutorial_pic/Chest_fly/OPEN.jpeg'),
                _stage == ExerciseStage.armsStretch
                    ? 'ARMS STRETCH'
                    : (_movement == HandMovementState.waitingForClose
                        ? 'CLOSE'
                        : 'OPEN'),
              ),
            ),
          ),
          if (_stage == ExerciseStage.armsStretch)
            Positioned(left: 12, bottom: 24, child: SafeArea(child: Container(padding: const EdgeInsets.all(10), color: Colors.black54,
              child: Text('L shoulder: ${_fmt(_leftHipAngle)}°  elbow: ${_fmt(_leftElbowAngle)}°\nR shoulder: ${_fmt(_rightHipAngle)}°  elbow: ${_fmt(_rightElbowAngle)}°', style: const TextStyle(fontSize: 13))))),
          if (_stage == ExerciseStage.openCloseHands)
            Positioned(
              left: 10,
              bottom: 18,
              child: SafeArea(
                child: Container(
                  padding: const EdgeInsets.all(8),
                  decoration: BoxDecoration(
                    color: Colors.black.withOpacity(.72),
                    borderRadius: BorderRadius.circular(8),
                  ),
                  child: DefaultTextStyle(
                    style: const TextStyle(fontSize: 11, color: Colors.white),
                    child: Builder(builder: (context) {
                      final pose = _debugHandPose;
                      String coord(Offset? point) => point == null
                          ? '--'
                          : '(${point.dx.toStringAsFixed(0)}, ${point.dy.toStringAsFixed(0)})';
                      return Column(
                        crossAxisAlignment: CrossAxisAlignment.start,
                        mainAxisSize: MainAxisSize.min,
                        children: [
                          Text('L wrist: ${coord(pose?.leftWrist)}'),
                          Text('R wrist: ${coord(pose?.rightWrist)}'),
                          Text('Wrist distance: ${pose?.normalizedWristDistance.toStringAsFixed(2) ?? '--'}'),
                          Text('Shoulder width: ${pose?.shoulderWidth.toStringAsFixed(0) ?? '--'} px'),
                          Text('Normalized distance: ${pose?.normalizedWristDistance.toStringAsFixed(2) ?? '--'}'),
                          Text('To target: ${pose?.targetDistance.toStringAsFixed(2) ?? '--'} shoulders'),
                          Text('Elbow span: ${pose?.elbowSpan.toStringAsFixed(2) ?? '--'} shoulders'),
                          Text('CLOSE detected: ${pose?.close ?? false}'),
                          Text('Stable: ${(_stableMilliseconds / 1000).toStringAsFixed(1)} / 0.8 s'),
                        ],
                      );
                    }),
                  ),
                ),
              ),
            ),
        ],
      ]),
    );
  }

  String _fmt(double? value) => value?.toStringAsFixed(0) ?? '--';

  Widget _referencePoseCard(String asset, String label) => Container(
        width: 108,
        padding: const EdgeInsets.all(5),
        decoration: BoxDecoration(
          color: Colors.black.withOpacity(.78),
          borderRadius: BorderRadius.circular(10),
          border: Border.all(color: Colors.white70, width: 1),
        ),
        child: Column(mainAxisSize: MainAxisSize.min, children: [
          ClipRRect(
            borderRadius: BorderRadius.circular(6),
            child: Image.asset(
              asset,
              width: 98,
              height: 148,
              fit: BoxFit.cover,
              errorBuilder: (context, error, stackTrace) => const SizedBox(
                width: 98,
                height: 148,
                child: Center(child: Icon(Icons.image_not_supported)),
              ),
            ),
          ),
          const SizedBox(height: 4),
          Text(label,
              maxLines: 1,
              overflow: TextOverflow.ellipsis,
              style: const TextStyle(fontSize: 10, fontWeight: FontWeight.bold)),
        ]),
      );
}

class _HandPose {
  const _HandPose({required this.open, required this.close, required this.head, required this.shoulderWidth, required this.leftWrist, required this.rightWrist, required this.normalizedWristDistance, required this.targetDistance, required this.elbowSpan});
  final bool open, close;
  final Offset head;
  final double shoulderWidth;
  final Offset leftWrist, rightWrist;
  final double normalizedWristDistance, targetDistance, elbowSpan;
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
    final scaleX = size.width / imageSize.width;
    final scaleY = size.height / imageSize.height;
    Offset point(PoseLandmark p) {
      final x = p.x * scaleX;
      final y = p.y * scaleY;
      return Offset(mirrored ? size.width - x : x, y);
    }
    final line = Paint()..color = Colors.yellow..strokeWidth = 4..strokeCap = StrokeCap.round;
    final dot = Paint()..color = Colors.yellow;
    for (final pose in poses) {
      for (final (a, b) in links) {
        final p = pose.landmarks[a], q = pose.landmarks[b];
        if (p != null && q != null) canvas.drawLine(point(p), point(q), line);
      }
      for (final landmark in pose.landmarks.values) { canvas.drawCircle(point(landmark), 5, dot); }
    }
  }
  @override
  bool shouldRepaint(covariant PosePainter oldDelegate) => oldDelegate.poses != poses || oldDelegate.imageSize != imageSize || oldDelegate.mirrored != mirrored;
}

enum TargetMode { open, close }

class TargetPainter extends CustomPainter {
  const TargetPainter({required this.mode, required this.head, required this.shoulderWidth, required this.imageSize, required this.mirrored, required this.openCorrect, required this.closeCorrect});
  final TargetMode mode;
  final Offset? head;
  final double? shoulderWidth;
  final Size imageSize;
  final bool mirrored, openCorrect, closeCorrect;
  @override
  void paint(Canvas canvas, Size size) {
    if (head == null || shoulderWidth == null || imageSize.isEmpty) return;
    final scaleX = size.width / imageSize.width;
    final scaleY = size.height / imageSize.height;
    Offset transform(Offset p) {
      final x = p.dx * scaleX;
      final y = p.dy * scaleY;
      return Offset(mirrored ? size.width - x : x, y);
    }
    final center = transform(head!);
    final color = ((mode == TargetMode.open && openCorrect) || (mode == TargetMode.close && closeCorrect)) ? Colors.green : Colors.red;
    final fill = Paint()..color = color.withOpacity(.16);
    final outline = Paint()..color = color..style = PaintingStyle.stroke..strokeWidth = 5;
    final radius = shoulderWidth! * scaleX * .34;
    if (mode == TargetMode.open) {
      final dx = shoulderWidth! * scaleX * .95;
      final dy = -shoulderWidth! * scaleY * .3;
      final leftTarget = center.translate(-dx, dy);
      final rightTarget = center.translate(dx, dy);
      canvas.drawCircle(leftTarget, radius, fill);
      canvas.drawCircle(leftTarget, radius, outline);
      canvas.drawCircle(rightTarget, radius, fill);
      canvas.drawCircle(rightTarget, radius, outline);
    } else {
      final topCenter = center.translate(0, -shoulderWidth! * scaleY * 1.05);
      canvas.drawCircle(topCenter, radius * 1.15, fill);
      canvas.drawCircle(topCenter, radius * 1.15, outline);
    }
  }
  @override
  bool shouldRepaint(covariant TargetPainter oldDelegate) => oldDelegate.mode != mode || oldDelegate.head != head || oldDelegate.shoulderWidth != shoulderWidth || oldDelegate.imageSize != imageSize || oldDelegate.mirrored != mirrored || oldDelegate.openCorrect != openCorrect || oldDelegate.closeCorrect != closeCorrect;
}
