import { useEffect, useMemo, useRef, useState } from 'react';
import { Alert, Button, Platform, StyleSheet, Text, TextInput, View } from 'react-native';
import axios, { isAxiosError } from 'axios';
import { CameraView, useCameraPermissions } from 'expo-camera';

type Detection = {
  bbox: { x: number; y: number; width: number; height: number };
  score: number;
  dog_hash: string;
  known: boolean;
  match_name: string | null;
  match_similarity: number | null;
  recommend_add: boolean;
};

type FrameAnalysis = {
  frame_size: { width: number; height: number };
  detections: Detection[];
};

const BACKEND_URL = process.env.EXPO_PUBLIC_BACKEND_URL ?? 'http://localhost:8000';

export default function HomeScreen() {
  const [permission, requestPermission] = useCameraPermissions();
  const cameraRef = useRef<CameraView | null>(null);
  const mountedRef = useRef(true);
  const analyzingRef = useRef(false);

  const [cameraReady, setCameraReady] = useState(false);
  const [overlaySize, setOverlaySize] = useState({ width: 0, height: 0 });
  const [analysis, setAnalysis] = useState<FrameAnalysis | null>(null);
  const [lastFrameUri, setLastFrameUri] = useState<string | null>(null);
  const [isAdding, setIsAdding] = useState(false);
  const [newDogName, setNewDogName] = useState('');

  useEffect(() => {
    mountedRef.current = true;
    return () => {
      mountedRef.current = false;
    };
  }, []);

  useEffect(() => {
    if (!cameraReady || !permission?.granted) return;

    let timer: ReturnType<typeof setTimeout> | null = null;

    const loop = async () => {
      await analyzeCurrentFrame();
      if (!mountedRef.current) return;
      timer = setTimeout(loop, 1200);
    };

    loop();

    return () => {
      if (timer) clearTimeout(timer);
    };
  }, [cameraReady, permission?.granted]);

  const unknownDogs = useMemo(
    () => (analysis?.detections ?? []).filter((detection) => detection.recommend_add),
    [analysis]
  );

  const analyzeCurrentFrame = async () => {
    if (analyzingRef.current || !cameraRef.current) return;

    try {
      analyzingRef.current = true;

      const photo = await cameraRef.current.takePictureAsync({
        quality: 0.5,
        base64: false,
        skipProcessing: true,
      });

      if (!photo?.uri) return;
      setLastFrameUri(photo.uri);

      const formData = new FormData();
      if (Platform.OS === 'web') {
        const fileResponse = await fetch(photo.uri);
        const blob = await fileResponse.blob();
        formData.append('file', blob, 'frame.jpg');
      } else {
        formData.append(
          'file',
          {
            uri: photo.uri,
            name: 'frame.jpg',
            type: 'image/jpeg',
          } as any
        );
      }

      const response = await axios.post<FrameAnalysis>(`${BACKEND_URL}/analyze-frame/`, formData, {
        headers: { 'Content-Type': 'multipart/form-data' },
      });

      if (!mountedRef.current) return;
      setAnalysis(response.data);
    } catch (error) {
      if (mountedRef.current) {
        console.error('Frame analysis failed:', error);
      }
    } finally {
      analyzingRef.current = false;
    }
  };

  const addUnknownDog = async (detection: Detection) => {
    if (!lastFrameUri) {
      Alert.alert('No frame available', 'Wait for a frame and try again.');
      return;
    }

    const trimmed = newDogName.trim();
    if (!trimmed) {
      Alert.alert('Name required', 'Enter a name before adding.');
      return;
    }

    try {
      setIsAdding(true);

      const formData = new FormData();
      if (Platform.OS === 'web') {
        const fileResponse = await fetch(lastFrameUri);
        const blob = await fileResponse.blob();
        formData.append('file', blob, 'frame.jpg');
      } else {
        formData.append(
          'file',
          {
            uri: lastFrameUri,
            name: 'frame.jpg',
            type: 'image/jpeg',
          } as any
        );
      }

      formData.append('name', trimmed);
      formData.append('x', String(detection.bbox.x));
      formData.append('y', String(detection.bbox.y));
      formData.append('width', String(detection.bbox.width));
      formData.append('height', String(detection.bbox.height));

      await axios.post(`${BACKEND_URL}/dogs/add-from-frame/`, formData, {
        headers: { 'Content-Type': 'multipart/form-data' },
      });

      setNewDogName('');
      Alert.alert('Added', `Saved ${trimmed} to dog database.`);
      await analyzeCurrentFrame();
    } catch (error) {
      Alert.alert('Add failed', getErrorMessage(error));
    } finally {
      setIsAdding(false);
    }
  };

  if (!permission) {
    return <View style={styles.center}><Text>Requesting camera permission...</Text></View>;
  }

  if (!permission.granted) {
    return (
      <View style={styles.center}>
        <Text style={styles.title}>Camera permission required</Text>
        <Button title="Allow camera" onPress={requestPermission} />
      </View>
    );
  }

  const frameWidth = analysis?.frame_size.width ?? 1;
  const frameHeight = analysis?.frame_size.height ?? 1;
  const scaleX = overlaySize.width / frameWidth;
  const scaleY = overlaySize.height / frameHeight;

  return (
    <View style={styles.container}>
      <Text style={styles.title}>Live Dog Detection</Text>
      <Text style={styles.meta}>Backend: {BACKEND_URL}</Text>

      <View
        style={styles.cameraWrapper}
        onLayout={(event) => {
          const { width, height } = event.nativeEvent.layout;
          setOverlaySize({ width, height });
        }}>
        <CameraView
          ref={(ref) => {
            cameraRef.current = ref;
          }}
          style={StyleSheet.absoluteFill}
          facing="back"
          onCameraReady={() => setCameraReady(true)}
        />

        {(analysis?.detections ?? []).map((detection, index) => {
          const left = detection.bbox.x * scaleX;
          const top = detection.bbox.y * scaleY;
          const width = detection.bbox.width * scaleX;
          const height = detection.bbox.height * scaleY;

          return (
            <View
              key={`${detection.dog_hash}-${index}`}
              style={[
                styles.box,
                {
                  left,
                  top,
                  width,
                  height,
                  borderColor: detection.known ? '#16a34a' : '#ef4444',
                },
              ]}>
              <Text style={styles.boxLabel}>
                {detection.known
                  ? `${detection.match_name} (${detection.match_similarity?.toFixed(2)})`
                  : 'Unknown dog'}
              </Text>
            </View>
          );
        })}
      </View>

      <Text style={styles.summary}>
        Detected dogs: {analysis?.detections.length ?? 0} | Unknown: {unknownDogs.length}
      </Text>

      {unknownDogs.length > 0 ? (
        <View style={styles.recommendCard}>
          <Text style={styles.recommendTitle}>Unknown dogs found</Text>
          <TextInput
            value={newDogName}
            onChangeText={setNewDogName}
            placeholder="Enter dog name"
            style={styles.input}
          />
          <Button
            title={isAdding ? 'Adding...' : 'Add first unknown dog to DB'}
            onPress={() => addUnknownDog(unknownDogs[0])}
            disabled={isAdding}
          />
        </View>
      ) : null}
    </View>
  );
}

function getErrorMessage(error: unknown): string {
  if (isAxiosError(error)) {
    return error.response?.data?.detail ?? error.message;
  }
  if (error instanceof Error) {
    return error.message;
  }
  return 'Unexpected error';
}

const styles = StyleSheet.create({
  container: {
    flex: 1,
    paddingTop: 56,
    paddingHorizontal: 16,
    backgroundColor: '#ffffff',
    gap: 10,
  },
  center: {
    flex: 1,
    alignItems: 'center',
    justifyContent: 'center',
    gap: 12,
    paddingHorizontal: 20,
  },
  title: {
    fontSize: 26,
    fontWeight: '700',
  },
  meta: {
    fontSize: 12,
    color: '#334155',
  },
  cameraWrapper: {
    marginTop: 6,
    width: '100%',
    aspectRatio: 3 / 4,
    borderRadius: 14,
    overflow: 'hidden',
    backgroundColor: '#0f172a',
    position: 'relative',
  },
  box: {
    position: 'absolute',
    borderWidth: 2,
  },
  boxLabel: {
    position: 'absolute',
    top: -20,
    left: 0,
    fontSize: 12,
    color: '#ffffff',
    backgroundColor: 'rgba(15, 23, 42, 0.85)',
    paddingHorizontal: 6,
    paddingVertical: 2,
  },
  summary: {
    fontSize: 14,
    color: '#111827',
  },
  recommendCard: {
    marginTop: 2,
    borderWidth: 1,
    borderColor: '#f59e0b',
    borderRadius: 12,
    padding: 12,
    gap: 8,
    backgroundColor: '#fffbeb',
  },
  recommendTitle: {
    fontWeight: '700',
    color: '#92400e',
  },
  input: {
    borderWidth: 1,
    borderColor: '#d1d5db',
    borderRadius: 8,
    paddingHorizontal: 10,
    paddingVertical: 8,
    backgroundColor: '#ffffff',
  },
});
